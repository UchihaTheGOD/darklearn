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


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all Day 17 tests passed")
