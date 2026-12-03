"""Tape vs Tensor on a TransformerBlock (Day 17, Month 6).

The Day 15 question, now for the transformer: the tape was ~2x
faster than the Tensor engine on MLPs (Day 16: 0.56-0.66x), but it
could not run a TransformerBlock — it had no softmax, LayerNorm,
tanh (for GELU) or transpose. Day 17 added those four ops, so this
example builds the *same* 1-block TinyGPT both ways and compares
time + loss:

- Tensor path: raw Tensor ops mirroring the tape block exactly —
  plain ``layer_norm`` (no gamma/beta), exact GELU, single-head
  causal attention, no biases on the Q/K/V/out projections (a
  benchmark harness, not ``nn.TransformerBlock``).
- Tape path: the same block from CoreTensor ops — embedding via
  ``gather_rows``, Q/K/V via ``@`` on (in, out)-layout leaves
  (the transpose of the Linear layout, so no transpose record is
  needed there), scores via ``q @ k.transpose()``, causal mask
  added as a constant, ``softmax``, fused ``gelu()`` (one record —
  Day 18; the composed form was 9 records and 24.1% of the step,
  see ``examples/profile_tape_block.py``).

Both paths start from the *same* weights (seeded Linears, read out
once), train the same 8-token window for 30 steps with the same
fused SGD step (lr 0.05, momentum 0.9), and minimise the same MSE
loss against one-hot next-token targets. The tape path builds a
fresh Tape + fresh leaves per step (one backward per tape, as in
``bench_tape_vs_tensor.py``) and that leaf-copy cost is inside its
timing. Constants the tape must not reuse across steps (positions,
causal mask, one-hot targets) are built fresh per step — a
CoreTensor registered on one tape cannot be reused on another.

    python3 examples/bench_tape_transformer.py
"""

import math
import sys
import time
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darklearn import (
    BPETokenizer, Embedding, GELU, Linear, Tensor,
    sinusoidal_positional_encoding,
)
from darklearn.darkcore import (
    CoreTensor, Tape, fused_sgd_step,
)

HERE = Path(__file__).resolve().parent
SEQ_LEN = 8
D_MODEL = 16
STEPS = 30
LR = 0.05
MOMENTUM = 0.9
SQRT_2_PI = math.sqrt(2.0 / math.pi)


def _transpose_flat(flat, rows, cols):
    """Transpose a flat row-major list: (rows, cols) -> (cols, rows)."""
    return [flat[r * cols + c] for c in range(cols) for r in range(rows)]


def _flat(nested):
    return [float(x) for row in nested for x in row]


def _onehot(targets, vocab):
    out = [0.0] * (len(targets) * vocab)
    for i, t in enumerate(targets):
        out[i * vocab + t] = 1.0
    return out


def _causal_mask(seq_len):
    """(seq, seq) flat list: 0 on/below the diagonal, -1e9 above."""
    return [0.0 if j <= i else -1e9
            for i in range(seq_len) for j in range(seq_len)]


def _tape_gelu(x):
    """Exact-tanh GELU composed from tape ops (see test_day17.py)."""
    x3 = x * x * x
    inner = (x + 0.044715 * x3) * SQRT_2_PI
    return 0.5 * x * (1.0 + inner.tanh())


# -- the block, both engines --------------------------------------------------

def tensor_block(x, P, scale, mask):
    """One pre-norm block from raw Tensor ops (single head)."""
    h = x.layer_norm()
    q = h.matmul_t(P["wq"])
    k = h.matmul_t(P["wk"])
    v = h.matmul_t(P["wv"])
    scores = q.matmul_t(k) * scale + mask
    attn = scores.softmax() @ v
    x = x + attn.matmul_t(P["wo"])
    h2 = x.layer_norm()
    m = h2.matmul_t(P["w1"]) + P["b1"]
    m = GELU()(m)
    m = m.matmul_t(P["w2"]) + P["b2"]
    return x + m


def tape_block(x, leaves, scale, mask):
    """The same block from CoreTensor ops. ``leaves`` holds the
    (in, out)-layout weights, i.e. the transpose of the Linear
    layout — so the projections are plain ``@``, no transpose
    record. The one real transpose is ``k.transpose()`` for the
    attention scores."""
    h = x.layer_norm()
    q = h @ leaves["wq"]
    k = h @ leaves["wk"]
    v = h @ leaves["wv"]
    scores = (q @ k.transpose()) * scale + mask
    attn = scores.softmax() @ v
    x = x + attn @ leaves["wo"]
    h2 = x.layer_norm()
    m = h2 @ leaves["w1"] + leaves["b1"]
    m = m.gelu()  # one fused record (Day 18); was _tape_gelu (9 records)
    m = m @ leaves["w2"] + leaves["b2"]
    return x + m


# -- shared setup ---------------------------------------------------------------

def make_weights(tok):
    """Seeded weights, read out once — both paths start identical."""
    emb = Embedding(tok.vocab_size, D_MODEL, seed=1)
    wq = Linear(D_MODEL, D_MODEL, seed=11)
    wk = Linear(D_MODEL, D_MODEL, seed=12)
    wv = Linear(D_MODEL, D_MODEL, seed=13)
    wo = Linear(D_MODEL, D_MODEL, seed=14)
    w1 = Linear(D_MODEL, 4 * D_MODEL, seed=15)
    w2 = Linear(4 * D_MODEL, D_MODEL, seed=16)
    wh = Linear(D_MODEL, tok.vocab_size, seed=17)
    P = {
        "emb": _flat(emb.weight.tolist()),
        "wq": _flat(wq.weight.tolist()), "wk": _flat(wk.weight.tolist()),
        "wv": _flat(wv.weight.tolist()), "wo": _flat(wo.weight.tolist()),
        "w1": _flat(w1.weight.tolist()), "b1": list(w1.bias.tolist()),
        "w2": _flat(w2.weight.tolist()), "b2": list(w2.bias.tolist()),
        "wh": _flat(wh.weight.tolist()), "bh": list(wh.bias.tolist()),
    }
    return P


def tensor_params(P, vocab):
    """Tensor-side params (Linear layout: weight is (out, in))."""
    def T(flat, shape):
        return Tensor(flat, shape=shape, requires_grad=True)
    return {
        "emb": T(P["emb"], (vocab, D_MODEL)),
        "wq": T(P["wq"], (D_MODEL, D_MODEL)),
        "wk": T(P["wk"], (D_MODEL, D_MODEL)),
        "wv": T(P["wv"], (D_MODEL, D_MODEL)),
        "wo": T(P["wo"], (D_MODEL, D_MODEL)),
        "w1": T(P["w1"], (4 * D_MODEL, D_MODEL)),
        "b1": T(P["b1"], (4 * D_MODEL,)),
        "w2": T(P["w2"], (D_MODEL, 4 * D_MODEL)),
        "b2": T(P["b2"], (D_MODEL,)),
        "wh": T(P["wh"], (vocab, D_MODEL)),
        "bh": T(P["bh"], (vocab,)),
    }


def tape_arrays(P, vocab):
    """Tape-side params as ``array('f')`` — weight leaves are stored
    transposed ((in, out)) so the projections are plain ``@``."""
    def A(flat):
        return array("f", flat)
    return {
        "emb": A(P["emb"]),
        "wq": A(_transpose_flat(P["wq"], D_MODEL, D_MODEL)),
        "wk": A(_transpose_flat(P["wk"], D_MODEL, D_MODEL)),
        "wv": A(_transpose_flat(P["wv"], D_MODEL, D_MODEL)),
        "wo": A(_transpose_flat(P["wo"], D_MODEL, D_MODEL)),
        "w1": A(_transpose_flat(P["w1"], 4 * D_MODEL, D_MODEL)),
        "b1": A(P["b1"]),
        "w2": A(_transpose_flat(P["w2"], D_MODEL, 4 * D_MODEL)),
        "b2": A(P["b2"]),
        "wh": A(_transpose_flat(P["wh"], vocab, D_MODEL)),
        "bh": A(P["bh"]),
    }


# -- training, one path at a time -------------------------------------------------

def train_tensor(P, ids, targets, vocab):
    """Tensor engine: 30 steps on one 8-token window."""
    params = tensor_params(P, vocab)
    plist = [params[k] for k in
             ("emb", "wq", "wk", "wv", "wo", "w1", "b1", "w2", "b2",
              "wh", "bh")]
    pos = sinusoidal_positional_encoding(SEQ_LEN, D_MODEL)
    mask = Tensor(_causal_mask(SEQ_LEN), shape=(SEQ_LEN, SEQ_LEN))
    onehot = Tensor(_onehot(targets, vocab),
                    shape=(SEQ_LEN - 1, vocab))
    scale = 1.0 / math.sqrt(D_MODEL)

    def loss_for():
        x = params["emb"].gather_rows(ids) + pos
        x = tensor_block(x, params, scale, mask)
        logits = x.matmul_t(params["wh"]) + params["bh"]
        # Next-token loss on positions 0..6 (7 targets).
        pred = logits.narrow(0, 0, SEQ_LEN - 1)
        diff = pred - onehot
        return (diff * diff).sum() / float((SEQ_LEN - 1) * vocab)

    first = loss_for().item()
    state = None
    t0 = time.perf_counter()
    for _ in range(STEPS):
        for p in plist:
            p.zero_grad()
        loss = loss_for()
        loss.backward()
        state = fused_sgd_step(
            [p._data for p in plist], [p.grad._data for p in plist],
            LR, momentum=MOMENTUM, state=state)
    elapsed = time.perf_counter() - t0
    return first, loss_for().item(), elapsed


def train_tape(A, ids, targets, vocab):
    """Tape engine: same window, same weights, same step."""
    pos_flat = sinusoidal_positional_encoding(
        SEQ_LEN, D_MODEL).tolist()
    pos_flat = _flat(pos_flat)
    mask_flat = _causal_mask(SEQ_LEN)
    onehot_flat = _onehot(targets, vocab)
    scale = 1.0 / math.sqrt(D_MODEL)
    n_records = 0

    def loss_for(tape):
        leaves = {
            "emb": tape.leaf(list(A["emb"]), shape=(vocab, D_MODEL)),
            "wq": tape.leaf(list(A["wq"]), shape=(D_MODEL, D_MODEL)),
            "wk": tape.leaf(list(A["wk"]), shape=(D_MODEL, D_MODEL)),
            "wv": tape.leaf(list(A["wv"]), shape=(D_MODEL, D_MODEL)),
            "wo": tape.leaf(list(A["wo"]), shape=(D_MODEL, D_MODEL)),
            "w1": tape.leaf(list(A["w1"]), shape=(D_MODEL, 4 * D_MODEL)),
            "b1": tape.leaf(list(A["b1"]), shape=(4 * D_MODEL,)),
            "w2": tape.leaf(list(A["w2"]), shape=(4 * D_MODEL, D_MODEL)),
            "b2": tape.leaf(list(A["b2"]), shape=(D_MODEL,)),
            "wh": tape.leaf(list(A["wh"]), shape=(D_MODEL, vocab)),
            "bh": tape.leaf(list(A["bh"]), shape=(vocab,)),
        }
        # Fresh constants per tape: a CoreTensor registered on one
        # tape cannot be reused on the next.
        pos = CoreTensor(pos_flat, shape=(SEQ_LEN, D_MODEL))
        mask = CoreTensor(mask_flat, shape=(SEQ_LEN, SEQ_LEN))
        onehot = CoreTensor(onehot_flat, shape=(SEQ_LEN - 1, vocab))
        x = leaves["emb"].gather_rows(ids) + pos
        x = tape_block(x, leaves, scale, mask)
        logits = x @ leaves["wh"] + leaves["bh"]
        # Next-token loss on positions 0..6 (CoreTensor has no
        # narrow — take the first 7 rows with gather_rows).
        pred = logits.gather_rows(list(range(SEQ_LEN - 1)))
        diff = pred - onehot
        loss = (diff * diff).sum() / float((SEQ_LEN - 1) * vocab)
        order = ("emb", "wq", "wk", "wv", "wo", "w1", "b1", "w2", "b2",
                 "wh", "bh")
        return loss, [leaves[k] for k in order]

    first = loss_for(Tape())[0].item()
    state = None
    order = ("emb", "wq", "wk", "wv", "wo", "w1", "b1", "w2", "b2",
             "wh", "bh")
    t0 = time.perf_counter()
    for _ in range(STEPS):
        tape = Tape()
        loss, leaves = loss_for(tape)
        n_records = len(tape.records)
        loss.backward()
        state = fused_sgd_step([A[k] for k in order],
                               [leaf.grad for leaf in leaves],
                               LR, momentum=MOMENTUM, state=state)
    elapsed = time.perf_counter() - t0
    return first, loss_for(Tape())[0].item(), elapsed, n_records


def check_tape_causal(A, ids, vocab):
    """Row 0 of a tape block must not move when token 7 changes —
    the causal mask is the only thing standing between them."""
    def run(seq):
        tape = Tape()
        leaves = {
            "wq": tape.leaf(list(A["wq"]), shape=(D_MODEL, D_MODEL)),
            "wk": tape.leaf(list(A["wk"]), shape=(D_MODEL, D_MODEL)),
            "wv": tape.leaf(list(A["wv"]), shape=(D_MODEL, D_MODEL)),
            "wo": tape.leaf(list(A["wo"]), shape=(D_MODEL, D_MODEL)),
            "w1": tape.leaf(list(A["w1"]), shape=(D_MODEL, 4 * D_MODEL)),
            "b1": tape.leaf(list(A["b1"]), shape=(4 * D_MODEL,)),
            "w2": tape.leaf(list(A["w2"]), shape=(4 * D_MODEL, D_MODEL)),
            "b2": tape.leaf(list(A["b2"]), shape=(D_MODEL,)),
        }
        emb = tape.leaf(list(A["emb"]), shape=(vocab, D_MODEL))
        pos = CoreTensor([0.0] * (SEQ_LEN * D_MODEL),
                         shape=(SEQ_LEN, D_MODEL))
        mask = CoreTensor(_causal_mask(SEQ_LEN),
                          shape=(SEQ_LEN, SEQ_LEN))
        x = emb.gather_rows(seq) + pos
        return tape_block(x, leaves, 1.0 / math.sqrt(D_MODEL),
                          mask).tolist()

    out1 = run(ids)
    changed = list(ids)
    changed[-1] = (changed[-1] + 1) % vocab
    out2 = run(changed)
    assert out1[0] == out2[0], "causal mask leaked: row 0 moved"
    assert out1[-1] != out2[-1], "last row must move when its token changes"


def main():
    text = (HERE / "darklearn_story.txt").read_text()
    tok = BPETokenizer()
    tok.train(text, vocab_size=384)
    ids = tok.encode(text)[:SEQ_LEN]
    targets = tok.encode(text)[1:SEQ_LEN]
    vocab = tok.vocab_size
    print(f"window: {tok.decode(ids)!r}  vocab: {vocab}  "
          f"d_model: {D_MODEL}  steps: {STEPS}")

    P = make_weights(tok)
    A = tape_arrays(P, vocab)
    check_tape_causal(A, ids, vocab)
    print("tape causal check: row 0 unchanged when token 7 changes")

    t_first, t_final, t_s = train_tensor(P, ids, targets, vocab)
    c_first, c_final, c_s, n_records = train_tape(A, ids, targets, vocab)

    print(f"Tensor engine: first loss {t_first:.4f} -> final "
          f"{t_final:.4f} in {t_s:.2f}s ({1000 * t_s / STEPS:.2f} ms/step)")
    print(f"Tape engine:   first loss {c_first:.4f} -> final "
          f"{c_final:.4f} in {c_s:.2f}s ({1000 * c_s / STEPS:.2f} ms/step)")
    print(f"tape records per step: {n_records} (block + head + MSE loss)")
    gap = abs(t_final - c_final)
    print(f"final-loss gap: {gap:.4f}  (tape/Tensor time ratio: "
          f"{c_s / t_s:.2f}x)")
    assert abs(t_first - c_first) < 1e-4, \
        f"paths disagree at step 0: {t_first:.4f} vs {c_first:.4f}"
    assert t_final < t_first, "Tensor path loss did not decrease"
    assert c_final < c_first, "tape path loss did not decrease"
    assert gap < 0.05, f"paths disagree on final loss: gap {gap:.4f}"
    print("OK — both engines train the same 1-block TinyGPT to the "
          "same loss; see the ratio above for whether the tape is "
          "faster on the transformer.")
    return c_s / t_s


if __name__ == "__main__":
    main()
