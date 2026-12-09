"""Day 24 tests (Month 6 — ``softmax._bw`` / ``gather_rows._bw`` via
``_from_raw``, C broadcast mul grads, C tape elementwise forward).

    python3 tests/test_day24.py

Runs with plain ``python3`` (no pytest needed), like the other
day files.
"""

import math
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


def _flat(t):
    return [v for row in t.tolist() for v in row] if len(t.shape) == 2 \
        else list(t.tolist())


def _softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    z = sum(exps)
    return [e / z for e in exps]


# -- softmax._bw via _from_raw (slice 1) --------------------------------------

def test_softmax_backward_uses_from_raw():
    # After a softmax backward, the stored grad is a _from_raw Tensor
    # (its _backward is the shared no-op) — no Tensor.__init__ ran
    # in the backward closure. Grads are the softmax Jacobian applied
    # to the upstream grad, per slice.
    # 1-d: loss = sum(softmax(x) * w), w = [1, 0, 0].
    x = [1.0, 2.0, 3.0]
    s = _softmax(x)
    a = Tensor(x, requires_grad=True)
    (a.softmax() * Tensor([1.0, 0.0, 0.0])).sum().backward()
    assert a.grad._backward is tensor_mod._noop_backward
    dot = s[0]
    _close(list(a.grad.tolist()),
           [s[0] * (1.0 - dot), s[1] * (0.0 - dot), s[2] * (0.0 - dot)])
    # 2-d, dim=-1 (row-wise): w picks the first column of each row.
    rows = [[1.0, 2.0], [0.5, -1.0]]
    ss = [_softmax(r) for r in rows]
    b = Tensor(rows, requires_grad=True)
    (b.softmax() * Tensor([[1.0, 0.0], [1.0, 0.0]])).sum().backward()
    assert b.grad._backward is tensor_mod._noop_backward
    want = []
    for r, sr in zip(rows, ss):
        dot = sr[0]
        want += [sr[0] * (1.0 - dot), sr[1] * (0.0 - dot)]
    _close(_flat(b.grad), want)
    # 2-d, dim=0 (column-wise): w picks the first row of each column.
    c = Tensor(rows, requires_grad=True)
    (c.softmax(dim=0) * Tensor([[1.0, 1.0], [0.0, 0.0]])).sum().backward()
    assert c.grad._backward is tensor_mod._noop_backward
    cols = [[rows[0][j], rows[1][j]] for j in range(2)]
    sc = [_softmax(col) for col in cols]
    want = []
    for j in range(2):
        dot = sc[j][0]
        want += [sc[j][0] * (1.0 - dot), sc[j][1] * (0.0 - dot)]
    # want is column-major; grad is row-major.
    want = [want[0], want[2], want[1], want[3]]
    _close(_flat(c.grad), want)
    print("test_softmax_backward_uses_from_raw OK")


def test_softmax_grads_parity_and_gradcheck():
    # Hand-computed grads on a 2-d row-wise softmax, and a gradcheck
    # on the 1-d case (gradcheck only supports 1-d inputs).
    a = Tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], requires_grad=True)
    w = Tensor([[0.5, -1.0, 2.0], [1.0, 1.0, 1.0]])
    (a.softmax() * w).sum().backward()
    want = []
    for r in range(2):
        xs = [1.0, 2.0, 3.0] if r == 0 else [0.0, 0.0, 0.0]
        s = _softmax(xs)
        ws = [0.5, -1.0, 2.0] if r == 0 else [1.0, 1.0, 1.0]
        dot = sum(wi * si for wi, si in zip(ws, s))
        want += [si * (wi - dot) for wi, si in zip(ws, s)]
    _close(_flat(a.grad), want)
    assert gradcheck(
        lambda v: (v.reshape((1, 3)).softmax() *
                   Tensor([[1.0, 0.0, 0.0]])).sum(),
        Tensor([1.0, 2.0, 3.0], requires_grad=True))
    print("test_softmax_grads_parity_and_gradcheck OK")


# -- gather_rows._bw via _from_raw (slice 2) ----------------------------------

def test_gather_rows_backward_uses_from_raw():
    # After a gather_rows backward, the stored grad is a _from_raw
    # Tensor (its _backward is the shared no-op) — no
    # Tensor.__init__ ran in the backward closure. A row gathered
    # twice gets the summed grad.
    a = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)
    (a.gather_rows([0, 2, 0]) * 2.0).sum().backward()
    assert a.grad._backward is tensor_mod._noop_backward
    _close(_flat(a.grad), [4.0, 4.0, 0.0, 0.0, 2.0, 2.0])
    print("test_gather_rows_backward_uses_from_raw OK")


def test_gather_rows_grads_parity_and_gradcheck():
    # Hand-computed grads with a repeated row, and a gradcheck
    # (gradcheck only supports 1-d inputs, so the 2-d case is
    # reshaped inside the checked function, as in the narrow test).
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    (a.gather_rows([1, 1]) * Tensor([[2.0, 3.0], [4.0, 5.0]])).sum().backward()
    _close(_flat(a.grad), [0.0, 0.0, 6.0, 8.0])
    assert gradcheck(
        lambda v: (v.reshape((2, 3)).gather_rows([1, 0, 1]) * 2.0).sum(),
        Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], requires_grad=True))
    print("test_gather_rows_grads_parity_and_gradcheck OK")


# -- C broadcast mul grads (slice 3) -------------------------------------------

def test_c_mul_grads_broadcast_matches():
    # Hand-computed cases, then random vs the Python loops: ga is the
    # elementwise product, gb is the column sums accumulated in row
    # order in double — the same order as the Python reduce loop.
    cases = [
        ([1.0, 2.0, 3.0, 4.0], [0.5, 1.5, 2.5, 3.5], [2.0, 3.0],
         2, 2, [2.0, 6.0, 6.0, 12.0], [8.0, 17.0]),
        ([1.0, 1.0, 1.0], [2.0, 3.0, 4.0], [5.0, 5.0, 5.0], 1, 3,
         [5.0, 5.0, 5.0], [2.0, 3.0, 4.0]),
        ([2.0] * 8, [1.0] * 8, [3.0], 8, 1, [6.0] * 8, [16.0]),
    ]
    for g, a, b, rows, cols, want_ga, want_gb in cases:
        ga, gb = dc.mul_grads_broadcast_c(array("f", g), array("f", a),
                                          array("f", b), rows, cols)
        assert isinstance(ga, array) and isinstance(gb, array)
        _close(list(ga), want_ga)
        _close(list(gb), want_gb)
    import random
    rng = random.Random(24)
    for rows, cols in ((8, 16), (8, 64), (3, 5), (1, 7)):
        g = [rng.uniform(-2, 2) for _ in range(rows * cols)]
        a = [rng.uniform(-2, 2) for _ in range(rows * cols)]
        b = [rng.uniform(-2, 2) for _ in range(cols)]
        ga, gb = dc.mul_grads_broadcast_c(array("f", g), array("f", a),
                                          array("f", b), rows, cols)
        want_ga = [gv * b[i % cols] for i, gv in enumerate(g)]
        want_gb = [sum(g[r * cols + c] * a[r * cols + c]
                       for r in range(rows)) for c in range(cols)]
        _close(list(ga), want_ga, tol=1e-4)
        _close(list(gb), want_gb, tol=1e-4)
    print("test_c_mul_grads_broadcast_matches OK")


def test_mul_broadcast_backward_uses_c_kernel():
    # The (m, n) * (n,) mul backward calls mul_grads_broadcast_c
    # once; the reversed (n,) * (m, n) case never does (it keeps
    # the Python path). Grads are right in both cases, and the
    # stored grads are _from_raw Tensors (shared no-op backward).
    calls = []
    orig = tensor_mod._mul_grads_broadcast_c

    def spy(g, a, b, rows, cols):
        calls.append((rows, cols))
        return orig(g, a, b, rows, cols)

    tensor_mod._mul_grads_broadcast_c = spy
    try:
        a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        b = Tensor([2.0, 3.0, 4.0], requires_grad=True)
        (a * b).sum().backward()
        assert calls == [(2, 3)], f"kernel calls: {calls}"
        assert a.grad._backward is tensor_mod._noop_backward
        assert b.grad._backward is tensor_mod._noop_backward
        _close(_flat(a.grad), [2.0, 3.0, 4.0, 2.0, 3.0, 4.0])
        _close(list(b.grad.tolist()), [5.0, 7.0, 9.0])
        # Reversed orientation: no C call, grads still right.
        calls.clear()
        c = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        d = Tensor([2.0, 3.0, 4.0], requires_grad=True)
        (d * c).sum().backward()
        assert calls == [], f"reversed mul used C: {calls}"
        _close(_flat(c.grad), [2.0, 3.0, 4.0, 2.0, 3.0, 4.0])
        _close(list(d.grad.tolist()), [5.0, 7.0, 9.0])
    finally:
        tensor_mod._mul_grads_broadcast_c = orig
    print("test_mul_broadcast_backward_uses_c_kernel OK")


def test_mul_broadcast_grads_parity_and_gradcheck():
    # C vs Python backward agree (toggle _C_AVAILABLE off between
    # two identical runs), and the 1-d-reshaped case gradchecks.
    def run():
        a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        b = Tensor([0.5, -1.5, 2.5], requires_grad=True)
        (a * b * Tensor([[2.0, 1.0, 0.5], [1.0, 2.0, 1.0]])).sum().backward()
        return _flat(a.grad), list(b.grad.tolist())

    ga_c, gb_c = run()
    tensor_mod._C_AVAILABLE = False
    try:
        ga_py, gb_py = run()
    finally:
        tensor_mod._C_AVAILABLE = True
    _close(ga_c, ga_py)
    _close(gb_c, gb_py)
    assert gradcheck(
        lambda v: (v.reshape((2, 3)) *
                   Tensor([1.0, 2.0, 3.0])).sum(),
        Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], requires_grad=True))
    print("test_mul_broadcast_grads_parity_and_gradcheck OK")


# -- C tape elementwise forward (slice 4) -------------------------------------

def _tape_run(fn, a_vals, b_vals):
    tape = dc.Tape()
    a = tape.leaf(list(a_vals), shape=(len(a_vals),))
    b = tape.leaf(list(b_vals), shape=(len(b_vals),))
    loss = fn(a, b)
    loss.backward()
    return loss.item(), list(a.grad), list(b.grad)


def _tape_gradcheck(fn, a_vals, b_vals, tol=1e-2):
    # Numeric vs analytic grads for a tape function of two leaves
    # (same pattern as Day 16's helper).
    eps = 1e-3

    def run(av, bv):
        return _tape_run(fn, av, bv)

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


def test_tape_elementwise_forward_uses_c():
    # The tape add/mul/sub forward calls broadcast_op_c once per
    # op when the shapes fit; div never does (no div op in the
    # kernel), and the reversed row-minus-matrix sub never does
    # either (it keeps the Python path). Values and grads are
    # right in every case.
    calls = []
    orig = dc.broadcast_op_c

    def spy(a, b, rows, cols, op):
        calls.append((rows, cols, op))
        return orig(a, b, rows, cols, op)

    dc.broadcast_op_c = spy
    try:
        tape = dc.Tape()
        a = tape.leaf([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
        b = tape.leaf([10.0, 20.0], shape=(2,))
        c = tape.leaf([0.5, 1.5, 2.5, 3.5], shape=(2, 2))
        loss = ((a + b) * c - b).sum()
        loss.backward()
        # add (2,2)+(2,): (2,2,0); mul (2,2)*(2,2): (1,4,2);
        # sub (2,2)-(2,): (2,2,1).
        assert calls == [(2, 2, 0), (1, 4, 2), (2, 2, 1)], \
            f"kernel calls: {calls}"
        _close(list(a.grad), [0.5, 1.5, 2.5, 3.5])
        # b gets +c summed down each column via (a + b), and -1
        # per row via (- b): [0.5+2.5-2, 1.5+3.5-2].
        _close(list(b.grad), [1.0, 3.0])
        _close(list(c.grad), [11.0, 22.0, 13.0, 24.0])
        # Div: no C call, grads still right.
        calls.clear()
        _tape_run(lambda x, y: (x / y).sum(), [6.0, 8.0], [2.0, 4.0])
        assert calls == [], f"div used C: {calls}"
        # Reversed sub (row - matrix): no C call, grads right.
        calls.clear()
        tape2 = dc.Tape()
        r = tape2.leaf([10.0, 20.0], shape=(2,))
        m = tape2.leaf([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
        (r - m).sum().backward()
        assert calls == [], f"reversed sub used C: {calls}"
        _close(list(r.grad), [2.0, 2.0])
        _close(list(m.grad), [-1.0, -1.0, -1.0, -1.0])
        # Reversed add (row + matrix): C call with swapped operands.
        calls.clear()
        tape3 = dc.Tape()
        r3 = tape3.leaf([10.0, 20.0], shape=(2,))
        m3 = tape3.leaf([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
        (r3 + m3).sum().backward()
        assert calls == [(2, 2, 0)], f"reversed add calls: {calls}"
        _close(list(r3.grad), [2.0, 2.0])
        _close(list(m3.grad), [1.0, 1.0, 1.0, 1.0])
    finally:
        dc.broadcast_op_c = orig
    print("test_tape_elementwise_forward_uses_c OK")


def test_tape_elementwise_forward_parity_and_gradcheck():
    # C vs Python forward agree (toggle C_AVAILABLE off between
    # two identical runs — forward and backward both), and the
    # elementwise ops gradcheck on the tape.
    def run():
        tape = dc.Tape()
        a = tape.leaf([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
        b = tape.leaf([2.0, 3.0], shape=(2,))
        loss = ((a + b) * (a - b) / 2.0).sum()
        loss.backward()
        return list(a.grad), list(b.grad)

    ga_c, gb_c = run()
    dc.C_AVAILABLE = False
    try:
        ga_py, gb_py = run()
    finally:
        dc.C_AVAILABLE = True
    _close(ga_c, ga_py)
    _close(gb_c, gb_py)
    _tape_gradcheck(lambda a, b: ((a + b) * (a - b)).sum(),
                    [1.0, 2.0, 3.0], [0.5, -1.0, 2.0])
    _tape_gradcheck(lambda a, b: ((a * 2.0) + (b - 1.0)).sum(),
                    [1.5, 2.5], [0.5, 1.5])
    print("test_tape_elementwise_forward_parity_and_gradcheck OK")


if __name__ == "__main__":
    test_softmax_backward_uses_from_raw()
    test_softmax_grads_parity_and_gradcheck()
    test_gather_rows_backward_uses_from_raw()
    test_gather_rows_grads_parity_and_gradcheck()
    test_c_mul_grads_broadcast_matches()
    test_mul_broadcast_backward_uses_c_kernel()
    test_mul_broadcast_grads_parity_and_gradcheck()
    test_tape_elementwise_forward_uses_c()
    test_tape_elementwise_forward_parity_and_gradcheck()
    print("day24 tests OK")
