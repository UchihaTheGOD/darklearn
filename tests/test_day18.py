"""Day 18 tests — plain asserts, runnable with pytest or directly:
    python3 tests/test_day18.py

Covers: (1) the ``CoreTensor.__init__`` fast path (Day 18 task 1,
mirrors Tensor's Day 17 fast path — flat lists and ``array('f')``
go straight to the array constructor in C, nested lists fall back
to ``_flatten``); (2) the fused tape GELU record (Day 18 task 4,
only if the tape-block profile says the composed GELU is a real
slice — see ``test_core_gelu_*`` below).
"""

import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darklearn.darkcore import CoreTensor, Tape


def _close(a, b, tol=1e-4):
    assert len(a) == len(b), f"length {len(a)} vs {len(b)}"
    err = max(abs(float(x) - float(y)) for x, y in zip(a, b)) if a else 0.0
    assert err < tol, f"max err {err} >= {tol}"
    return err


def _close_2d(a, b, tol=1e-4):
    for ra, rb in zip(a, b):
        _close(ra, rb, tol)


def _tape_gradcheck_1(fn, a_vals, tol=1e-2):
    """Numeric vs analytic grads for a tape function of one leaf.

    ``fn(a)`` must return a scalar CoreTensor on a fresh Tape.
    Finite differences on each element of ``a``.
    """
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


# -- CoreTensor.__init__ fast path ------------------------------------------

def test_core_init_fast_path_flat_list():
    # Flat list: values + shape, int elements convert to float32.
    t = CoreTensor([1, 2.5, -3])
    assert t.shape == (3,)
    _close(t.tolist(), [1.0, 2.5, -3.0])
    t2 = CoreTensor([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
    assert t2.shape == (2, 2)
    _close_2d(t2.tolist(), [[1.0, 2.0], [3.0, 4.0]])
    # Empty list keeps its (0,) shape.
    assert CoreTensor([]).shape == (0,)
    # Nested lists still go through _flatten (shape inferred).
    t3 = CoreTensor([[1.0, 2.0], [3.0, 4.0]])
    assert t3.shape == (2, 2)
    _close_2d(t3.tolist(), [[1.0, 2.0], [3.0, 4.0]])
    # Tuple input still works (via _flatten, not the list fast path).
    assert CoreTensor((1.0, 2.0)).shape == (2,)
    # Scalar still works.
    assert CoreTensor(5.0).shape == ()
    # A numeric string still converts (old _flatten behaviour,
    # via the TypeError fallback, not the array constructor).
    assert CoreTensor(["1.5"]).tolist() == [1.5]
    # array('f') input is copied, not aliased.
    src = array("f", [1.0, 2.0])
    t4 = CoreTensor(src)
    src[0] = 99.0
    _close(t4.tolist(), [1.0, 2.0])
    # CoreTensor input is copied, not aliased.
    t5 = CoreTensor(t4)
    t4._data[0] = 99.0
    _close(t5.tolist(), [1.0, 2.0])
    # Shape mismatches still raise.
    for bad in ([1.0, 2.0], [[1.0, 2.0]]):
        try:
            CoreTensor(bad, shape=(3,))
        except ValueError:
            pass
        else:
            raise AssertionError("shape mismatch must raise ValueError")


def test_core_init_fast_path_leaf_and_detach():
    # Tape.leaf from a flat list (the per-step leaf path in the
    # tape benches) and detach() (which builds from a list) keep
    # working, and the leaf's data is a copy of the source list.
    tape = Tape()
    src = [1.0, 2.0, 3.0, 4.0]
    leaf = tape.leaf(src, shape=(2, 2))
    assert leaf.shape == (2, 2)
    src[0] = 99.0
    _close_2d(leaf.tolist(), [[1.0, 2.0], [3.0, 4.0]])
    d = leaf.detach()
    assert d.shape == (2, 2)
    assert d._tape is None
    _close_2d(d.tolist(), [[1.0, 2.0], [3.0, 4.0]])
    leaf._data[0] = 99.0
    _close_2d(d.tolist(), [[1.0, 2.0], [3.0, 4.0]])


def test_core_init_fast_path_gradcheck():
    # Ops built from flat lists (the fast path's inputs) still
    # differentiate exactly — mul + sub + sum end to end.
    _tape_gradcheck_1(
        lambda a: ((a * 2.0 - 1.0) * (a * 2.0 - 1.0)).sum(),
        [1.0, 2.0, 3.0])


# -- fused tape GELU (OP_GELU) ------------------------------------------------

def _composed_gelu(x):
    """The 9-record composed GELU from bench_tape_transformer.py."""
    import math
    c = math.sqrt(2.0 / math.pi)
    x3 = x * x * x
    inner = (x + 0.044715 * x3) * c
    return 0.5 * x * (1.0 + inner.tanh())


def test_core_gelu_forward():
    import math
    from darklearn import GELU as NNGELU
    # Forward matches nn.GELU's formula, computed in plain Python.
    vals = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    c = math.sqrt(2.0 / math.pi)
    expected = [0.5 * x * (1.0 + math.tanh(c * (x + 0.044715 * x ** 3)))
                for x in vals]
    x = CoreTensor(list(vals))
    _close(x.gelu().tolist(), expected, tol=1e-5)
    # And matches the nn.GELU module on a 2-d input.
    t = CoreTensor([[-1.0, 0.5], [2.0, -0.25]], shape=(2, 2))
    from darklearn import Tensor
    nn_out = NNGELU()(Tensor([[-1.0, 0.5], [2.0, -0.25]])).tolist()
    _close_2d(t.gelu().tolist(), nn_out, tol=1e-4)


def test_core_gelu_matches_composed():
    # Fused vs composed: same values and same grads on one tape each.
    vals = [-1.5, -0.25, 0.0, 0.75, 2.0]

    def run(fused):
        tape = Tape()
        a = tape.leaf(list(vals))
        y = a.gelu() if fused else _composed_gelu(a)
        loss = (y * y).sum()
        loss.backward()
        return y.tolist(), list(a.grad)

    y_f, g_f = run(True)
    y_c, g_c = run(False)
    _close(y_f, y_c, tol=1e-4)
    _close(g_f, g_c, tol=1e-4)


def test_core_gelu_gradcheck():
    _tape_gradcheck_1(lambda a: (a.gelu() * a.gelu()).sum(),
                      [0.5, -1.0, 1.5])
    _tape_gradcheck_1(lambda a: a.gelu().sum(), [-2.0, 0.0, 2.0])


def test_core_gelu_no_tape():
    # Plain value, no tape: still works, no record created.
    x = CoreTensor([1.0, -1.0])
    y = x.gelu()
    assert y._tape is None
    assert len(y.tolist()) == 2
    assert y.tolist()[0] > 0.0 > y.tolist()[1]


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all Day 18 tests passed")
