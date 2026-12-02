"""Day 17 tests — plain asserts, runnable with pytest or directly:
    python3 tests/test_day17.py

Covers: (1) the C ``matmul_t`` forward (A @ B.T, no transposed copy);
(2) the ``Tensor.__init__`` fast path for flat lists / ``array('f')``
inputs (Day 17 audit: ``_flatten`` was called 93,588 times per epoch,
93,135 of them top-level from ``__init__`` — the Python list comp
inside it ran once per construction); (3) the new tape ops
(softmax, layer_norm, tanh, transpose) that let the tape run a
TransformerBlock; (4) a tape embedding + linear head that trains.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darklearn import Tensor
from darklearn.autograd import gradcheck


def _close(a, b, tol=1e-4):
    assert len(a) == len(b), f"length {len(a)} vs {len(b)}"
    err = max(abs(float(x) - float(y)) for x, y in zip(a, b)) if a else 0.0
    assert err < tol, f"max err {err} >= {tol}"
    return err


def _close_2d(a, b, tol=1e-4):
    for ra, rb in zip(a, b):
        _close(ra, rb, tol)


# -- C matmul_t forward -------------------------------------------------------

def _matmul_t_py(a, b, m, k, n):
    """Reference Python forward for C = A @ B.T (same loops as _bw)."""
    out = [0.0] * (m * n)
    for i in range(m):
        for j in range(n):
            out[i * n + j] = sum(a[i * k + t] * b[j * k + t]
                                 for t in range(k))
    return out


def test_c_matmul_t_forward_matches():
    from darklearn import C_AVAILABLE, matmul_t_c
    if not C_AVAILABLE:
        print("SKIP test_c_matmul_t_forward_matches (C core not built)")
        return
    import random
    from array import array
    rng = random.Random(17)
    for (m, k, n) in [(1, 1, 1), (2, 3, 4), (8, 16, 16), (8, 16, 384),
                      (5, 7, 3)]:
        a = [rng.uniform(-1, 1) for _ in range(m * k)]
        b = [rng.uniform(-1, 1) for _ in range(n * k)]
        out_c = matmul_t_c(array("f", a), array("f", b), m, k, n)
        _close(list(out_c), _matmul_t_py(a, b, m, k, n), tol=1e-5)


def test_matmul_t_forward_uses_c():
    # Same forward values through the public op whether the C path
    # or the Python fallback runs, and gradcheck still passes with
    # the C forward in place (backward already uses the C grads).
    from darklearn import C_AVAILABLE
    import darklearn.tensor as tensor_mod
    import random
    rng = random.Random(17)
    a = Tensor([[rng.uniform(-1, 1) for _ in range(4)] for _ in range(3)],
               requires_grad=True)
    b = Tensor([[rng.uniform(-1, 1) for _ in range(4)] for _ in range(5)],
               requires_grad=True)
    out_c = a.matmul_t(b)
    ref = _matmul_t_py(list(a._data), list(b._data), 3, 4, 5)
    _close(list(out_c._data), ref, tol=1e-5)
    if C_AVAILABLE:
        tensor_mod._C_AVAILABLE = False  # force the Python loops
        try:
            out_py = a.matmul_t(b)
        finally:
            tensor_mod._C_AVAILABLE = True
        _close(list(out_c._data), list(out_py._data), tol=1e-5)
    assert gradcheck(lambda t: t.reshape((1, 3)).matmul_t(
        Tensor([[0.5, -1.0, 2.0], [1.0, 0.0, -0.5]])).sum(),
        Tensor([1.0, 2.0, 3.0], requires_grad=True))
    print(f"(C path {'on' if C_AVAILABLE else 'off'} for "
          f"test_matmul_t_forward_uses_c)")


# -- Tensor.__init__ fast path (Day 17 _flatten audit) --------------------

def test_init_fast_path_flat_list():
    from array import array
    # Flat list: values + shape, int elements convert to float32.
    t = Tensor([1, 2.5, -3])
    assert t.shape == (3,)
    _close(t.tolist(), [1.0, 2.5, -3.0])
    t2 = Tensor([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
    assert t2.shape == (2, 2)
    _close_2d(t2.tolist(), [[1.0, 2.0], [3.0, 4.0]])
    # Empty list keeps its (0,) shape.
    assert Tensor([]).shape == (0,)
    # Nested lists still go through _flatten (shape inferred).
    t3 = Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert t3.shape == (2, 2)
    _close_2d(t3.tolist(), [[1.0, 2.0], [3.0, 4.0]])
    # Tuple input still works (via _flatten, not the list fast path).
    assert Tensor((1.0, 2.0)).shape == (2,)
    # Scalar still works.
    assert Tensor(5.0).shape == ()
    # A numeric string still converts (old _flatten behaviour,
    # via the TypeError fallback, not the array constructor).
    assert Tensor(["1.5"]).tolist() == [1.5]
    # array('f') input is copied, not aliased.
    src = array("f", [1.0, 2.0])
    t4 = Tensor(src)
    src[0] = 99.0
    _close(t4.tolist(), [1.0, 2.0])
    # Tensor input is copied, not aliased.
    t5 = Tensor(t4)
    t4._data[0] = 99.0
    _close(t5.tolist(), [1.0, 2.0])
    # Shape mismatches still raise.
    try:
        Tensor([1.0, 2.0], shape=(3,))
    except ValueError:
        pass
    else:
        raise AssertionError("shape mismatch must raise ValueError")
    try:
        Tensor([[1.0, 2.0]], shape=(3,))
    except ValueError:
        pass
    else:
        raise AssertionError("nested shape mismatch must raise ValueError")


def test_init_fast_path_gradcheck():
    # Ops built from flat lists (the fast path's inputs) still
    # differentiate exactly — matmul_t + add + sum end to end.
    assert gradcheck(lambda t: (t.reshape((1, 3)).matmul_t(
        Tensor([[0.5, -1.0, 2.0], [1.0, 0.0, -0.5]])) + 1.0).sum(),
        Tensor([1.0, 2.0, 3.0], requires_grad=True))


# -- CoreTensor softmax / layer_norm / tanh / transpose --------------------

def _tape_gradcheck_1(fn, a_vals, tol=1e-2):
    """Numeric vs analytic grads for a tape function of one leaf.

    ``fn(a)`` must return a scalar CoreTensor on a fresh Tape.
    Finite differences on each element of ``a``.
    """
    from darklearn.darkcore import CoreTensor, Tape
    eps = 1e-3

    def run(av):
        tape = Tape()
        a = tape.leaf(list(av), shape=(len(av),))
        loss = fn(a)
        loss.backward()
        return loss.item(), list(a.grad)

    val, ga = run(a_vals)
    for i in range(len(a_vals)):
        up = list(a_vals)
        dn = list(a_vals)
        up[i] += eps
        dn[i] -= eps
        vp, _ = run(up)
        vm, _ = run(dn)
        num = (vp - vm) / (2 * eps)
        assert abs(ga[i] - num) < tol, (
            f"grad mismatch leaf[0][{i}]: analytic {ga[i]}, numeric {num}")


def test_core_softmax_forward_and_grad():
    from darklearn.darkcore import CoreTensor, Tape
    import math
    tape = Tape()
    a = tape.leaf([0.0, 0.0, 0.0])
    _close(a.softmax().tolist(), [1.0 / 3] * 3)
    b = tape.leaf([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
    out = b.softmax()
    e = [math.exp(v - 2.0) for v in (1.0, 2.0)]
    s = sum(e)
    _close_2d(out.tolist(), [[e[0] / s, e[1] / s],
                             [e[0] / s, e[1] / s]])
    # Rows sum to 1; grad flows (checked numerically below).
    out.sum().backward()
    _close(list(b.grad), [0.0, 0.0, 0.0, 0.0])  # sum of a softmax row is 1
    _tape_gradcheck_1(lambda t: (t.softmax() * 2.0).sum(),
                      [0.5, -1.0, 2.0, 0.25])
    _tape_gradcheck_1(lambda t: ((t.softmax() - 0.5) *
                                 (t.softmax() - 0.5)).sum(),
                      [1.0, 2.0, 0.5])


def test_core_softmax_dim0_and_errors():
    from darklearn.darkcore import CoreTensor, Tape
    tape = Tape()
    b = tape.leaf([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
    out = b.softmax(dim=0)
    # Columns softmaxed: column 0 is softmax([1, 3]), column 1 [2, 4].
    import math
    e0 = [math.exp(1.0 - 3.0), 1.0]
    s0 = sum(e0)
    _close_2d(out.tolist(), [[e0[0] / s0, e0[0] / s0],
                             [e0[1] / s0, e0[1] / s0]])
    # No tape: plain values still softmax.
    x = CoreTensor([0.0, 0.0])
    _close(x.softmax().tolist(), [0.5, 0.5])
    v = tape.leaf([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                  shape=(2, 2, 2))
    try:
        v.softmax().tolist()
    except ValueError:
        pass
    else:
        raise AssertionError("softmax on 3-d must raise ValueError")


def test_core_layernorm_forward_and_grad():
    from darklearn.darkcore import CoreTensor, Tape
    import math
    tape = Tape()
    a = tape.leaf([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
    out = a.layer_norm()
    # Row [1, 2]: mean 1.5, var 0.25, inv ~ 1/sqrt(0.25) = 2.
    inv = 1.0 / math.sqrt(0.25 + 1e-5)
    _close_2d(out.tolist(), [[-0.5 * inv, 0.5 * inv],
                             [-0.5 * inv, 0.5 * inv]])
    # A constant row normalises to zeros (var 0 -> inv 1/sqrt(eps)).
    c = tape.leaf([5.0, 5.0, 5.0, 5.0], shape=(2, 2))
    _close_2d(c.layer_norm().tolist(), [[0.0, 0.0], [0.0, 0.0]])
    _tape_gradcheck_1(lambda t: (t.layer_norm() * 2.0).sum(),
                      [1.0, 2.0, 3.0, 4.0])
    _tape_gradcheck_1(lambda t: ((t.layer_norm() - 1.0) *
                                 (t.layer_norm() - 1.0)).sum(),
                      [0.5, -1.5, 2.0, 0.25])
    v = tape.leaf([1.0] * 8, shape=(2, 2, 2))
    try:
        v.layer_norm().tolist()
    except ValueError:
        pass
    else:
        raise AssertionError("layer_norm on 3-d must raise ValueError")


def test_core_tanh_forward_and_grad():
    from darklearn.darkcore import CoreTensor, Tape
    import math
    tape = Tape()
    a = tape.leaf([0.0, 1.0, -1.0])
    _close(a.tanh().tolist(), [math.tanh(v) for v in (0.0, 1.0, -1.0)])
    _tape_gradcheck_1(lambda t: (t.tanh() * 3.0).sum(),
                      [0.5, -1.0, 2.0])
    # No tape: plain values still tanh.
    x = CoreTensor([0.0, 2.0])
    _close(x.tanh().tolist(), [0.0, math.tanh(2.0)])


def test_core_gelu_composed():
    # GELU (exact tanh form) composed from tape ops — the piece the
    # tape TransformerBlock needs — matches nn.GELU forward + grads.
    from darklearn.darkcore import CoreTensor, Tape
    from darklearn.nn import GELU
    import math
    SQRT_2_PI = math.sqrt(2.0 / math.pi)

    def tape_gelu(x):
        x3 = x * x * x
        inner = (x + 0.044715 * x3) * SQRT_2_PI
        return 0.5 * x * (1.0 + inner.tanh())

    tape = Tape()
    a = tape.leaf([0.5, -1.0, 2.0, 0.25])
    out = tape_gelu(a)
    t = Tensor([0.5, -1.0, 2.0, 0.25], requires_grad=True)
    _close(out.tolist(), GELU()(t).tolist(), tol=1e-5)
    out.sum().backward()
    GELU()(t).sum().backward()
    _close(list(a.grad), list(t.grad._data), tol=1e-4)
    _tape_gradcheck_1(lambda t: (tape_gelu(t)).sum(),
                      [0.5, -1.0, 2.0])


def test_core_transpose_forward_and_grad():
    from darklearn.darkcore import CoreTensor, Tape
    tape = Tape()
    a = tape.leaf([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], shape=(2, 3))
    out = a.transpose()
    assert out.shape == (3, 2)
    _close_2d(out.tolist(), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
    assert a.T.tolist() == out.tolist(), ".T must match .transpose()"
    # Grad of a transpose is the transpose of the grad.
    (out * 2.0).sum().backward()
    _close(list(a.grad), [2.0] * 6)
    # Double transpose is the identity (forward + grad).
    tape2 = Tape()
    b = tape2.leaf([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
    (b.transpose().transpose() * 3.0).sum().backward()
    _close(list(b.grad), [3.0] * 4)
    _close_2d(b.transpose().transpose().tolist(), [[1.0, 2.0],
                                                   [3.0, 4.0]])
    v = tape.leaf([1.0, 2.0, 3.0])
    try:
        v.transpose().tolist()
    except ValueError:
        pass
    else:
        raise AssertionError("transpose on 1-d must raise ValueError")


# -- tape embedding + linear head trains --------------------------------------

def test_tape_embedding_trains():
    # Mirror of Day 7's test_embedding_trains, on the tape: an
    # embedding table (gather_rows) + linear head learns token
    # parity (even -> 1, odd -> 0) and same-parity embeddings end up
    # closer than cross-parity. Day 16 gave the tape gather_rows;
    # Day 17 gives it the training loop to use it.
    from array import array
    from darklearn.darkcore import CoreTensor, Tape, fused_sgd_step
    import random
    rng = random.Random(7)
    vocab, d = 8, 4
    emb = array("f", [rng.uniform(-0.5, 0.5) for _ in range(vocab * d)])
    w = array("f", [rng.uniform(-0.5, 0.5) for _ in range(d)])
    b = array("f", [0.0])
    ids = list(range(vocab))
    y = [1.0 if i % 2 == 0 else 0.0 for i in ids]
    state = None

    def loss_for(tape):
        e = tape.leaf(list(emb), shape=(vocab, d))
        wt = tape.leaf(list(w), shape=(d, 1))
        bt = tape.leaf(list(b), shape=(1,))
        h = e.gather_rows(ids)
        pred = h @ wt + bt
        diff = pred - CoreTensor(y, shape=(vocab, 1))
        return (diff * diff).sum() / float(vocab), (e, wt, bt)

    first = loss_for(Tape())[0].item()
    for _ in range(150):
        tape = Tape()
        loss, leaves = loss_for(tape)
        loss.backward()
        state = fused_sgd_step([emb, w, b],
                               [leaf.grad for leaf in leaves],
                               lr=0.1, momentum=0.9, state=state)
    final = loss_for(Tape())[0].item()
    assert final < first * 0.1, f"tape embedding loss {first:.4f} -> {final:.4f}"
    # Same-parity embeddings closer than cross-parity (as Day 7).
    import math

    def dist(i, j):
        return math.sqrt(sum((emb[i * d + k] - emb[j * d + k]) ** 2
                             for k in range(d)))
    same = dist(0, 2) + dist(1, 3)
    cross = dist(0, 1) + dist(2, 3)
    assert same < cross, f"same-parity {same:.3f} !< cross-parity {cross:.3f}"


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all Day 17 tests passed")
