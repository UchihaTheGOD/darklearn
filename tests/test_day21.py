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


# -- Tensor._from_raw fast grad construction (slice 3) ----------------------

def test_from_raw_matches_init():
    # Same values and shape as Tensor(...), but a leaf: no grad,
    # no parents, requires_grad False, and the shared no-op backward.
    raw = array("f", [1.0, -2.0, 3.5, 0.0])
    t = Tensor._from_raw(raw, (2, 2))
    assert t.shape == (2, 2) and t.tolist() == [[1.0, -2.0], [3.5, 0.0]]
    assert t.requires_grad is False and t.grad is None
    assert t._prev == () and t._op == ""
    assert t._backward is tensor_mod._noop_backward
    assert t._backward() is None
    # Ownership: the Tensor holds the array itself, not a copy —
    # mutating the source mutates the Tensor. Callers must only
    # pass fresh arrays (the C kernels return fresh ones).
    raw[0] = 99.0
    assert t.tolist()[0][0] == 99.0


def test_from_raw_c_paths_used():
    # After a C-path matmul backward, the stored grads are
    # _from_raw Tensors (their _backward is the shared no-op).
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b = Tensor([[0.5, -1.0], [2.0, 0.5]], requires_grad=True)
    (a @ b).sum().backward()
    assert a.grad._backward is tensor_mod._noop_backward
    assert b.grad._backward is tensor_mod._noop_backward
    _close([v for row in a.grad.tolist() for v in row],
           [-0.5, 2.5, -0.5, 2.5])
    _close([v for row in b.grad.tolist() for v in row],
           [4.0, 4.0, 6.0, 6.0])
    # Same for matmul_t and mul C paths.
    c = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    d = Tensor([[0.5, -1.0], [2.0, 0.5]], requires_grad=True)
    (c.matmul_t(d)).sum().backward()
    assert c.grad._backward is tensor_mod._noop_backward
    e = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    f = Tensor([[0.5, -1.0], [2.0, 0.5]], requires_grad=True)
    (e * f).sum().backward()
    assert e.grad._backward is tensor_mod._noop_backward


def test_from_raw_grads_parity_and_gradcheck():
    # C-path grads (via _from_raw) match the Python fallback grads
    # exactly, and the scalar closures still gradcheck.
    import random
    rng = random.Random(21)

    def run(use_c, a_vals, b_vals, w_vals):
        tensor_mod._C_AVAILABLE = use_c
        try:
            a = Tensor(a_vals, requires_grad=True)
            b = Tensor(b_vals, requires_grad=True)
            w = Tensor(w_vals, requires_grad=True)
            loss = ((a @ b).matmul_t(w)).sum() + (a * 0.5).sum()
            loss.backward()
            return (a.grad.tolist(), b.grad.tolist(), w.grad.tolist())
        finally:
            tensor_mod._C_AVAILABLE = True

    a_vals = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(2)]
    b_vals = [[rng.uniform(-1, 1) for _ in range(2)] for _ in range(3)]
    w_vals = [[rng.uniform(-1, 1) for _ in range(2)] for _ in range(2)]
    c_grads = run(True, a_vals, b_vals, w_vals)
    py_grads = run(False, a_vals, b_vals, w_vals)
    for cg, pg in zip(c_grads, py_grads):
        _close([v for row in cg for v in row],
               [v for row in pg for v in row], tol=1e-5)

    def fn(x):
        return ((x * 2.0 + 1.0) / 3.0 - x).sum()

    assert gradcheck(fn, Tensor([0.5, -1.0, 2.0], requires_grad=True))


def test_from_raw_copy_on_write_still_holds():
    # The Day 16 fan-out rule survives _from_raw: a shared grad is
    # copied before the second accumulation, so the intermediate
    # .grad read stays correct.
    a = Tensor([1.0, 2.0], requires_grad=True)
    b = Tensor([3.0, 4.0], requires_grad=True)
    c = a + b
    d = a * 2.0
    (c.sum() + d.sum()).backward()
    _close(a.grad.tolist(), [3.0, 3.0])
    _close(c.grad.tolist(), [1.0, 1.0])


# -- C mul grads + C row-reduction for the tape backward (slice 5) --------

def _tape_run_mul(a_vals, b_vals, shape):
    """(a * b).sum() on a fresh tape; returns (a.grad, b.grad)."""
    tape = dc.Tape()
    a = tape.leaf(list(a_vals), shape=shape)
    b = tape.leaf(list(b_vals), shape=shape)
    (a * b).sum().backward()
    return list(a.grad), list(b.grad)


def test_tape_mul_c_matches_python():
    # Same grads through the tape mul backward whether the C path
    # or the Python fallback runs (toggle dc.C_AVAILABLE).
    import random
    rng = random.Random(21)
    for shape in ((2, 3), (8, 16), (8, 64)):
        n = shape[0] * shape[1]
        av = [rng.uniform(-2, 2) for _ in range(n)]
        bv = [rng.uniform(-2, 2) for _ in range(n)]
        c_grads = _tape_run_mul(av, bv, shape)
        dc.C_AVAILABLE = False
        try:
            py_grads = _tape_run_mul(av, bv, shape)
        finally:
            dc.C_AVAILABLE = True
        for cg, pg in zip(c_grads, py_grads):
            _close(cg, pg, tol=1e-5)


def test_tape_mul_uses_c_kernel():
    # The same-shape tape mul backward calls mul_grads_c once;
    # the broadcast case never does (it keeps the Python path).
    calls = []
    orig = dc.mul_grads_c

    def spy(g, a, b, n):
        calls.append(n)
        return orig(g, a, b, n)

    dc.mul_grads_c = spy
    try:
        ga, gb = _tape_run_mul([1.0, 2.0, 3.0, 4.0],
                               [0.5, -1.0, 2.0, 0.5], (2, 2))
        assert calls == [4], f"mul_grads_c calls: {calls}"
        _close(ga, [0.5, -1.0, 2.0, 0.5])
        _close(gb, [1.0, 2.0, 3.0, 4.0])
        # Broadcast (2, 2) * (2,): no C call, grads still right.
        calls.clear()
        tape = dc.Tape()
        a = tape.leaf([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
        b = tape.leaf([10.0, 20.0], shape=(2,))
        (a * b).sum().backward()
        assert calls == [], f"broadcast mul used C: {calls}"
        _close(list(a.grad), [10.0, 20.0, 10.0, 20.0])
        _close(list(b.grad), [4.0, 6.0])
    finally:
        dc.mul_grads_c = orig


def test_tape_reduce_rows_uses_c():
    # The tape bias-add backward (x + b, (8, 16) -> (16,)) calls
    # reduce_rows_c once; C off gives the same grads.
    calls = []
    orig = dc.reduce_rows_c

    def spy(g, rows, cols):
        calls.append((rows, cols))
        return orig(g, rows, cols)

    dc.reduce_rows_c = spy
    try:
        tape = dc.Tape()
        x = tape.leaf([0.5] * 128, shape=(8, 16))
        b = tape.leaf([1.0] * 16, shape=(16,))
        (x + b).sum().backward()
        assert calls == [(8, 16)], f"reduce_rows_c calls: {calls}"
        _close(list(b.grad), [8.0] * 16)
    finally:
        dc.reduce_rows_c = orig
    dc.C_AVAILABLE = False
    try:
        tape = dc.Tape()
        x = tape.leaf([0.5] * 128, shape=(8, 16))
        b = tape.leaf([1.0] * 16, shape=(16,))
        (x + b).sum().backward()
        _close(list(b.grad), [8.0] * 16)
    finally:
        dc.C_AVAILABLE = True


def _tape_gradcheck(fn, a_vals, b_vals, tol=1e-2):
    """Numeric vs analytic grads for a tape function of two leaves."""
    eps = 1e-3

    def run(av, bv):
        tape = dc.Tape()
        a = tape.leaf(list(av), shape=(len(av),))
        b = tape.leaf(list(bv), shape=(len(bv),))
        loss = fn(a, b)
        loss.backward()
        return loss.item(), list(a.grad), list(b.grad)

    val, ga, gb = run(a_vals, b_vals)
    for which in (0, 1):
        for i in range(len(a_vals) if which == 0 else len(b_vals)):
            up = list(a_vals) if which == 0 else list(b_vals)
            dn = list(up)
            up[i] += eps
            dn[i] -= eps
            vp, _, _ = run(up, b_vals) if which == 0 else run(a_vals, up)
            vm, _, _ = run(dn, b_vals) if which == 0 else run(a_vals, dn)
            num = (vp - vm) / (2 * eps)
            ana = ga[i] if which == 0 else gb[i]
            assert abs(ana - num) < tol, (
                f"grad mismatch leaf {which}[{i}]: analytic {ana}, "
                f"numeric {num}")


def test_tape_mul_gradcheck():
    # Mul backward (C path) and mul + bias-add (C row reduction)
    # both gradcheck.
    _tape_gradcheck(lambda a, b: ((a * b) * (a * b)).sum(),
                    [1.0, -2.0, 0.5], [0.5, 1.5, -1.0])
    _tape_gradcheck(lambda a, b: ((a * b) + b).sum(),
                    [1.0, -2.0, 0.5], [0.5, 1.5, -1.0])


if __name__ == "__main__":
    test_c_reduce_rows_matches()
    print("test_c_reduce_rows_matches OK")
    test_reduce_grad_uses_c_kernel()
    print("test_reduce_grad_uses_c_kernel OK")
    test_reduce_grad_gradcheck()
    print("test_reduce_grad_gradcheck OK")
    test_reduce_grad_other_cases_unchanged()
    print("test_reduce_grad_other_cases_unchanged OK")
    test_from_raw_matches_init()
    print("test_from_raw_matches_init OK")
    test_from_raw_c_paths_used()
    print("test_from_raw_c_paths_used OK")
    test_from_raw_grads_parity_and_gradcheck()
    print("test_from_raw_grads_parity_and_gradcheck OK")
    test_from_raw_copy_on_write_still_holds()
    print("test_from_raw_copy_on_write_still_holds OK")
    test_tape_mul_c_matches_python()
    print("test_tape_mul_c_matches_python OK")
    test_tape_mul_uses_c_kernel()
    print("test_tape_mul_uses_c_kernel OK")
    test_tape_reduce_rows_uses_c()
    print("test_tape_reduce_rows_uses_c OK")
    test_tape_mul_gradcheck()
    print("test_tape_mul_gradcheck OK")
    print("day21 tests OK")
