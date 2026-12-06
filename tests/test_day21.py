"""Day 21 tests (Month 6 — C row-reduction for ``_reduce_grad``,
``Tensor._from_raw`` fast grad construction, tape per-op backward
profile + the next C tape kernel).

    python3 tests/test_day21.py

Runs with plain ``python3`` (no pytest needed), like the other
day files.
"""

import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darklearn import Tensor, gradcheck
from darklearn import darkcore as dc
from darklearn import tensor as tensor_mod


def _close(a, b, tol=1e-5):
    assert len(a) == len(b), f"length {len(a)} vs {len(b)}"
    for x, y in zip(a, b):
        assert abs(float(x) - float(y)) <= tol, f"{x} vs {y} (tol {tol})"


# -- C row-reduction for _reduce_grad (slice 2) -----------------------------

def test_c_reduce_rows_matches():
    # Column sums, hand-computed and random, vs the Python loop —
    # the kernel accumulates in double in row order, the same order
    # as the Python loop, so results match to float32 rounding.
    cases = [
        ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3, [5.0, 7.0, 9.0]),
        ([0.5, -0.5, 1.5, -1.5], 1, 4, [0.5, -0.5, 1.5, -1.5]),
        ([1.0] * 8, 8, 1, [8.0]),
    ]
    for vals, rows, cols, want in cases:
        got = dc.reduce_rows_c(array("f", vals), rows, cols)
        assert isinstance(got, array), "kernel returns array('f')"
        _close(list(got), want)
    import random
    rng = random.Random(21)
    for rows, cols in ((8, 16), (8, 64), (8, 384), (3, 5)):
        vals = [rng.uniform(-2, 2) for _ in range(rows * cols)]
        got = list(dc.reduce_rows_c(array("f", vals), rows, cols))
        want = [sum(vals[r * cols + c] for r in range(rows))
                for c in range(cols)]
        _close(got, want, tol=1e-4)
    # Zero-size: empty bytes, no crash.
    assert list(dc.reduce_rows_c(array("f", []), 0, 3)) == [0.0, 0.0, 0.0]
    assert list(dc.reduce_rows_c(array("f", []), 2, 0)) == []


def test_reduce_grad_uses_c_kernel():
    # The (m, n) -> (n,) branch calls reduce_rows_c when the C core
    # is built: spy on the wrapper and check the grad values, then
    # force the Python path and check the same grads come back.
    import darklearn.tensor as tmod
    calls = []
    orig = dc.reduce_rows_c

    def spy(g, rows, cols):
        calls.append((rows, cols))
        return orig(g, rows, cols)

    tmod._reduce_rows_c = spy
    try:
        x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=False)
        b = Tensor([10.0, 20.0], requires_grad=True)
        (x + b).sum().backward()
        assert calls == [(2, 2)], f"reduce_rows_c calls: {calls}"
        _close(b.grad.tolist(), [2.0, 2.0])
    finally:
        tmod._reduce_rows_c = orig
    # Python fallback (C off) gives the same grads.
    tmod._C_AVAILABLE = False
    try:
        b2 = Tensor([10.0, 20.0], requires_grad=True)
        (x + b2).sum().backward()
        _close(b2.grad.tolist(), [2.0, 2.0])
    finally:
        tmod._C_AVAILABLE = True


def test_reduce_grad_gradcheck():
    # A (2, 3) + (3,) broadcast add still gradchecks with the C
    # reduction in place (the bias grad is the row reduction).
    def fn(b):
        x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        return (x + b).sum()
    b = Tensor([0.5, -1.0, 2.0], requires_grad=True)
    assert gradcheck(fn, b)


def test_reduce_grad_other_cases_unchanged():
    # Same-shape still returns the grad itself (Day 16 sharing),
    # scalar-sum still sums, and a bad reduction still raises.
    g = Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert g._reduce_grad(g, (2, 2)) is g
    s = Tensor([[1.0, 2.0], [3.0, 4.0]])._reduce_grad(g, ())
    assert s.shape == () and abs(s.tolist() - 10.0) < 1e-6
    try:
        g._reduce_grad(g, (3,))
    except ValueError:
        pass
    else:
        raise AssertionError("bad reduction did not raise")


if __name__ == "__main__":
    test_c_reduce_rows_matches()
    print("test_c_reduce_rows_matches OK")
    test_reduce_grad_uses_c_kernel()
    print("test_reduce_grad_uses_c_kernel OK")
    test_reduce_grad_gradcheck()
    print("test_reduce_grad_gradcheck OK")
    test_reduce_grad_other_cases_unchanged()
    print("test_reduce_grad_other_cases_unchanged OK")
    print("day21 tests OK")
