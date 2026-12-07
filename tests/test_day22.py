"""Day 22 tests (Month 6 — ``narrow._bw`` via ``_from_raw``, C GELU grads
for the tape backward, forward-phase profile).

    python3 tests/test_day22.py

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


# -- narrow._bw via _from_raw (slice 1) --------------------------------------

def test_narrow_backward_uses_from_raw():
    # After a narrow backward, the stored grad is a _from_raw Tensor
    # (its _backward is the shared no-op) — no Tensor.__init__ ran
    # in the backward closure. Grads are the scatter: zeros outside
    # the block, upstream grad inside it.
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    (a.narrow(0, 1, 1) * 2.0).sum().backward()
    assert a.grad._backward is tensor_mod._noop_backward
    _close([v for row in a.grad.tolist() for v in row],
           [0.0, 0.0, 0.0, 2.0, 2.0, 2.0])
    b = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    (b.narrow(1, 1, 2) * 3.0).sum().backward()
    assert b.grad._backward is tensor_mod._noop_backward
    _close([v for row in b.grad.tolist() for v in row],
           [0.0, 3.0, 3.0, 0.0, 3.0, 3.0])
    c = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    (c.narrow(0, 1, 2) * 5.0).sum().backward()
    assert c.grad._backward is tensor_mod._noop_backward
    _close(list(c.grad.tolist()), [0.0, 5.0, 5.0, 0.0])


def test_narrow_grads_parity_and_gradcheck():
    # Narrow grads match hand-computed values on both dims, and the
    # 1-d case still gradchecks (gradcheck only supports 1-d inputs,
    # so the 2-d case is checked by hand instead).
    a = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)
    loss = (a.narrow(0, 1, 2) * 2.0).sum() + (a.narrow(1, 1, 1) * 3.0).sum()
    loss.backward()
    # Rows 1-2 get 2.0 everywhere; column 1 gets 3.0 everywhere;
    # the overlap (rows 1-2, col 1) gets both terms.
    _close([v for row in a.grad.tolist() for v in row],
           [0.0, 3.0, 2.0, 5.0, 2.0, 5.0])
    def f(x):
        y = x.reshape((2, 3)).narrow(0, 1, 1)
        return (y * y).sum()
    x = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], requires_grad=True)
    assert gradcheck(f, x), "narrow gradcheck failed"


def test_narrow_fanout_no_aliasing():
    # Two narrows of the same parent, summed: the second accumulation
    # must not rewrite the first grad (the _from_raw grad is fresh,
    # so _accum's ownership + copy-on-write rules from Days 14/16
    # decide what is safe — this pins the narrow case of it).
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    n1 = a.narrow(0, 0, 1)
    n2 = a.narrow(0, 1, 1)
    (n1.sum() + 2.0 * n2.sum()).backward()
    _close([v for row in a.grad.tolist() for v in row],
           [1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    # The intermediate grad read stays correct after backward too.
    assert a.grad.tolist()[0][0] == 1.0


# -- C GELU grads for the tape backward (slice 2) -----------------------------

def _py_gelu_grad(g, x, t):
    import math
    c = math.sqrt(2.0 / math.pi)
    a = 0.044715
    return [gi * (0.5 * (1.0 + ti)
                  + 0.5 * xi * (1.0 - ti * ti)
                  * c * (1.0 + 3.0 * a * xi * xi))
            for gi, xi, ti in zip(g, x, t)]


def _tape_gelu_grads(x_vals, g_vals):
    # Run a tape GELU backward and return the leaf grad (the loss
    # multiplies the GELU output by the given upstream grads via a
    # second leaf, so the grad is exactly gelu'(x) * g).
    import math
    tape = dc.Tape()
    a = tape.leaf(list(x_vals), shape=(len(x_vals),))
    w = tape.leaf(list(g_vals), shape=(len(g_vals),))
    (a.gelu() * w).sum().backward()
    return list(a.grad)


def test_c_gelu_grads_matches():
    # Kernel vs the Python formula — hand values, random values,
    # and the zero-size case. Double accumulation in C, stored
    # float32, so results match to float32 rounding.
    import math
    import random
    c = math.sqrt(2.0 / math.pi)
    a = 0.044715
    x = [0.5, -1.0, 1.5, 0.0, -2.5, 2.5]
    t = [math.tanh(c * (v + a * v ** 3)) for v in x]
    g = [1.0, 2.0, -1.0, 0.5, -0.5, 3.0]
    got = list(dc.gelu_grads_c(array("f", g), array("f", x),
                               array("f", t), len(x)))
    _close(got, _py_gelu_grad(g, x, t), tol=1e-6)
    rng = random.Random(22)
    for n in (8, 64, 512):
        x = [rng.uniform(-3, 3) for _ in range(n)]
        t = [math.tanh(c * (v + a * v ** 3)) for v in x]
        g = [rng.uniform(-2, 2) for _ in range(n)]
        got = list(dc.gelu_grads_c(array("f", g), array("f", x),
                                   array("f", t), n))
        _close(got, _py_gelu_grad(g, x, t), tol=1e-5)
    assert list(dc.gelu_grads_c(array("f", []), array("f", []),
                                array("f", []), 0)) == []


def test_gelu_backward_uses_c_kernel():
    # The fused GELU record's backward calls gelu_grads_c once;
    # the same grads come back from the Python path when the C
    # core is switched off. Grads are checked against the analytic
    # formula, not just against each other.
    calls = []
    orig = dc.gelu_grads_c

    def spy(g, x, t, n):
        calls.append(n)
        return orig(g, x, t, n)

    dc.gelu_grads_c = spy
    try:
        x_vals = [0.5, -1.0, 1.5, 0.0]
        g_vals = [1.0, 2.0, -1.0, 0.5]
        ga = _tape_gelu_grads(x_vals, g_vals)
        assert calls == [4], f"gelu_grads_c calls: {calls}"
        import math
        c = math.sqrt(2.0 / math.pi)
        a = 0.044715
        t = [math.tanh(c * (v + a * v ** 3)) for v in x_vals]
        _close(ga, _py_gelu_grad(g_vals, x_vals, t), tol=1e-6)
        # Python path (C off): same grads, no kernel call.
        calls.clear()
        dc.C_AVAILABLE = False
        try:
            ga_py = _tape_gelu_grads(x_vals, g_vals)
        finally:
            dc.C_AVAILABLE = True
        assert calls == [], f"Python path used C: {calls}"
        _close(ga_py, ga, tol=1e-6)
    finally:
        dc.gelu_grads_c = orig


def test_c_gelu_grads_gradcheck():
    # Numeric vs analytic grads through the C GELU backward
    # (same helper shape as Day 18's _tape_gradcheck_1).
    eps = 1e-3

    def run(av, use_c):
        dc.C_AVAILABLE = use_c
        try:
            tape = dc.Tape()
            a = tape.leaf(list(av), shape=(len(av),))
            loss = (a.gelu() * a.gelu()).sum()
            loss.backward()
            return loss.item(), list(a.grad)
        finally:
            dc.C_AVAILABLE = True

    a_vals = [0.5, -1.0, 1.5]
    for use_c in (True, False):
        val, ga = run(a_vals, use_c)
        for i in range(len(a_vals)):
            up = list(a_vals)
            dn = list(a_vals)
            up[i] += eps
            dn[i] -= eps
            v_up, _ = run(up, use_c)
            v_dn, _ = run(dn, use_c)
            num = (v_up - v_dn) / (2 * eps)
            assert abs(num - ga[i]) <= 1e-2, \
                f"use_c={use_c} i={i}: numeric {num} vs analytic {ga[i]}"


if __name__ == "__main__":
    test_narrow_backward_uses_from_raw()
    print("test_narrow_backward_uses_from_raw OK")
    test_narrow_grads_parity_and_gradcheck()
    print("test_narrow_grads_parity_and_gradcheck OK")
    test_narrow_fanout_no_aliasing()
    print("test_narrow_fanout_no_aliasing OK")
    test_c_gelu_grads_matches()
    print("test_c_gelu_grads_matches OK")
    test_gelu_backward_uses_c_kernel()
    print("test_gelu_backward_uses_c_kernel OK")
    test_c_gelu_grads_gradcheck()
    print("test_c_gelu_grads_gradcheck OK")
    print("day22 tests OK")
