"""Day 30 tests (Month 6 — C unary exp/log/neg/tanh forwards + grads,
array-first sigmoid/pow/clamp/max).

    python3 tests/test_day30.py

Runs with plain ``python3`` (no pytest needed), like the other
day files.
"""

import math
import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import darklearn.darkcore as dc
from darklearn import Tensor
from darklearn import tensor as tensor_mod
from darklearn.autograd import gradcheck


def _close(a, b, tol=1e-5):
    assert len(a) == len(b), f"length {len(a)} vs {len(b)}"
    for x, y in zip(a, b):
        assert abs(x - y) <= tol, f"{x} vs {y} (tol {tol})"


def _flat(t):
    return list(t._data)


# -- C unary kernels (slice 1) -----------------------------------------------

def test_unary_fwd_c_matches_python():
    # unary_fwd (op 0=exp, 1=log, 2=neg, 3=tanh) vs the Python list
    # comps in Tensor.exp/log/__neg__/tanh, stored as float32 —
    # bit-identical, not just close.
    if not dc.C_AVAILABLE:
        print("SKIP test_unary_fwd_c_matches_python (C core not built)")
        return
    x = array("f", [-2.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    cases = [
        (0, [math.exp(float(v)) for v in x]),
        (2, [-float(v) for v in x]),
        (3, [math.tanh(float(v)) for v in x]),
    ]
    xp = array("f", [0.5, 1.0, 2.0, 4.0])
    cases.append((1, [math.log(float(v)) for v in xp]))
    for op, expected in cases:
        src = xp if op == 1 else x
        raw = dc._C.unary_fwd(src, len(src), op)
        got = array("f")
        got.frombytes(raw)
        assert list(got) == list(array("f", expected)), \
            f"op {op}: {list(got)} vs {list(array('f', expected))}"
    print("test_unary_fwd_c_matches_python OK")


def test_unary_grads_c_matches_python():
    # unary_grads vs the Python loops in the _bw closures, with the
    # grads recomputed from the INPUT (Day 30 decision): exp is
    # g*exp(x), tanh is g*(1-tanh(x)^2), log is g/x, neg is -g.
    if not dc.C_AVAILABLE:
        print("SKIP test_unary_grads_c_matches_python (C core not built)")
        return
    g = array("f", [0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
    x = array("f", [-2.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    cases = [
        (0, [float(gv) * math.exp(float(xv))
             for gv, xv in zip(g, x)]),
        (2, [-float(gv) for gv in g]),
        (3, [float(gv) * (1.0 - math.tanh(float(xv)) ** 2)
             for gv, xv in zip(g, x)]),
    ]
    xp = array("f", [0.5, 1.0, 2.0, 4.0])
    gp = array("f", [0.1, -0.2, 0.3, 0.4])
    cases.append((1, [float(gv) / float(xv)
                      for gv, xv in zip(gp, xp)]))
    for op, expected in cases:
        src = xp if op == 1 else x
        gg = gp if op == 1 else g
        raw = dc._C.unary_grads(gg, src, len(gg), op)
        got = array("f")
        got.frombytes(raw)
        assert list(got) == list(array("f", expected)), \
            f"op {op}: {list(got)} vs {list(array('f', expected))}"
    print("test_unary_grads_c_matches_python OK")


def test_unary_fwd_errors():
    # The kernel preserves the Python path's errors: log raises
    # ValueError for x <= 0 (as math.log does), exp raises
    # OverflowError only when math.exp itself overflows the double
    # (x > ~709). A finite result above float32 range saturates
    # to inf — array('f', [2.7e43]) is inf, it does not raise —
    # so exp(100) is inf on both paths, not an error.
    if not dc.C_AVAILABLE:
        print("SKIP test_unary_fwd_errors (C core not built)")
        return
    for bad, exc in ((array("f", [0.0]), ValueError),
                     (array("f", [-1.0]), ValueError),
                     (array("f", [800.0]), OverflowError)):
        op = 1 if exc is ValueError else 0
        try:
            dc._C.unary_fwd(bad, 1, op)
        except exc:
            pass
        else:
            raise AssertionError(f"op {op} on {list(bad)} did not raise")
    raw = dc._C.unary_fwd(array("f", [100.0]), 1, 0)
    got = array("f")
    got.frombytes(raw)
    assert math.isinf(got[0]) and got[0] > 0, f"exp(100) should be +inf: {list(got)}"
    assert list(array("f", [math.exp(100.0)])) == list(got), \
        "exp(100) must match the Python array('f') saturation"
    try:
        dc._C.unary_fwd(array("f", [1.0]), 1, 4)
    except ValueError:
        pass
    else:
        raise AssertionError("op 4 did not raise ValueError")
    print("test_unary_fwd_errors OK")


def test_unary_zero_size():
    # Zero-size inputs return empty bytes, forward and backward.
    if not dc.C_AVAILABLE:
        print("SKIP test_unary_zero_size (C core not built)")
        return
    for op in (0, 1, 2, 3):
        assert dc._C.unary_fwd(array("f", []), 0, op) == b"", op
        assert dc._C.unary_grads(array("f", []), array("f", []), 0, op) \
            == b"", op
    x = Tensor([], shape=(0,), requires_grad=True)
    for build in (lambda t: t.exp(), lambda t: t.log(),
                  lambda t: -t, lambda t: t.tanh()):
        loss = build(x).sum()
        loss.backward()
        assert list(x.grad._data) == []
    print("test_unary_zero_size OK")


# -- Tensor wiring (slice 3) ---------------------------------------------------

def test_unary_forward_uses_c_kernel():
    # exp / log / neg / tanh forwards take the C kernel when built.
    if not dc.C_AVAILABLE:
        print("SKIP test_unary_forward_uses_c_kernel (C core not built)")
        return
    calls = []
    real = tensor_mod._unary_fwd_c

    def spy(x, n, op):
        calls.append(op)
        return real(x, n, op)

    tensor_mod._unary_fwd_c = spy
    try:
        a = Tensor([0.5, 1.5, 2.5])
        _ = a.exp()
        _ = a.log()
        _ = -a
        _ = a.tanh()
    finally:
        tensor_mod._unary_fwd_c = real
    assert calls == [0, 1, 2, 3], f"unary fwd calls: {calls}"
    print("test_unary_forward_uses_c_kernel OK")


def test_unary_backward_uses_c_kernel():
    # exp / log / neg / tanh backwards take the C grad kernel.
    if not dc.C_AVAILABLE:
        print("SKIP test_unary_backward_uses_c_kernel (C core not built)")
        return
    calls = []
    real = tensor_mod._unary_grads_c

    def spy(g, v, n, op):
        calls.append(op)
        return real(g, v, n, op)

    tensor_mod._unary_grads_c = spy
    try:
        for build in (lambda t: t.exp().sum(), lambda t: t.log().sum(),
                      lambda t: (-t).sum(), lambda t: t.tanh().sum()):
            x = Tensor([0.5, 1.5, 2.5], requires_grad=True)
            build(x).backward()
    finally:
        tensor_mod._unary_grads_c = real
    assert calls == [0, 1, 2, 3], f"unary grad calls: {calls}"
    print("test_unary_backward_uses_c_kernel OK")


def test_unary_c_python_parity():
    # C on vs off: forward values and grads identical for all four
    # ops (the grads recompute from the input on both paths).
    if not dc.C_AVAILABLE:
        print("SKIP test_unary_c_python_parity (C core not built)")
        return
    old = tensor_mod._C_AVAILABLE
    try:
        vals = [0.5, 1.5, 2.5]
        for build in (lambda t: t.exp(), lambda t: t.log(),
                      lambda t: -t, lambda t: t.tanh()):
            results = {}
            for use_c in (True, False):
                tensor_mod._C_AVAILABLE = use_c
                x = Tensor(vals, requires_grad=True)
                out = build(x)
                out.sum().backward()
                results[use_c] = (list(out._data), list(x.grad._data))
            assert results[True] == results[False], \
                f"{build}: C {results[True]} vs Python {results[False]}"
    finally:
        tensor_mod._C_AVAILABLE = old
    print("test_unary_c_python_parity OK")


def test_unary_grads_recompute_from_input():
    # The pinned decision: the exp/tanh grads equal the OLD
    # float64-list computation (g * math.exp(float(x)) and
    # g * (1 - tanh(float(x))^2)) — NOT g times the stored
    # float32 output, which moves the grad by 1 ulp and shifted
    # train_tiny_lm 12 epochs/0.4000 -> 11/0.5588 when the kernel
    # first read the output.
    if not dc.C_AVAILABLE:
        print("SKIP test_unary_grads_recompute_from_input (C core not built)")
        return
    x = Tensor([0.5, 1.5, 2.5], requires_grad=True)
    g = [0.25, -0.5, 1.0]
    for build, old_formula in (
        (lambda t: t.exp(),
         lambda gv, xv: float(gv) * math.exp(float(xv))),
        (lambda t: t.tanh(),
         lambda gv, xv: float(gv) * (1.0 - math.tanh(float(xv)) ** 2)),
    ):
        out = build(x)
        out.grad = Tensor(g)
        out._backward()
        expected = [old_formula(gv, xv)
                    for gv, xv in zip(g, [0.5, 1.5, 2.5])]
        assert list(x.grad._data) == list(array("f", expected)), \
            f"{build}: {list(x.grad._data)} vs {list(array('f', expected))}"
        x.zero_grad()
    print("test_unary_grads_recompute_from_input OK")


def test_unary_tensor_errors():
    # The Tensor-level errors match on both paths: log(0) /
    # log(-1) ValueError, exp(800) OverflowError; exp(100) is +inf
    # on both (array('f') saturates, it does not raise).
    for use_c in ((True, False) if dc.C_AVAILABLE else (False,)):
        old = tensor_mod._C_AVAILABLE
        tensor_mod._C_AVAILABLE = use_c
        try:
            for bad, exc in ((lambda: Tensor([0.0]).log(), ValueError),
                             (lambda: Tensor([-1.0]).log(), ValueError),
                             (lambda: Tensor([800.0]).exp(), OverflowError)):
                try:
                    bad()
                except exc:
                    pass
                else:
                    raise AssertionError(
                        f"C={use_c}: {bad} did not raise {exc}")
            out = Tensor([100.0]).exp()
            assert math.isinf(float(out._data[0])) and out._data[0] > 0, \
                f"C={use_c}: exp(100) should be +inf: {list(out._data)}"
        finally:
            tensor_mod._C_AVAILABLE = old
    print("test_unary_tensor_errors OK")


def test_unary_gradcheck():
    v = Tensor([0.5, 1.5, 2.5], requires_grad=True)
    assert gradcheck(lambda t: t.exp().sum(), v)
    assert gradcheck(lambda t: t.log().sum(), v)
    assert gradcheck(lambda t: (-t).sum(), v)
    assert gradcheck(lambda t: t.tanh().sum(), v)
    assert gradcheck(lambda t: t.sigmoid().sum(), v)
    assert gradcheck(lambda t: t.pow(2.0).sum(), v)
    assert gradcheck(lambda t: t.clamp(0.0, 3.0).sum(), v)
    print("test_unary_gradcheck OK")


def test_max_gradcheck():
    # Well-separated values, so the finite-difference steps never
    # flip the argmax.
    v = Tensor([1.0, 5.0, 3.0], requires_grad=True)
    assert gradcheck(lambda t: t.max().sum(), v)
    print("test_max_gradcheck OK")


# -- array-first sigmoid/pow/clamp/max (slice 4) -------------------------------

def test_sigmoid_pow_clamp_max_use_new_raw():
    # sigmoid / pow / clamp / max forwards pass a fresh array to
    # _new (Day 29 exp treatment) instead of routing a list
    # through __init__.
    calls = []
    real = Tensor._new_raw

    def spy(self, data, shape, parents, op, backward_fn):
        calls.append(op)
        return real(self, data, shape, parents, op, backward_fn)

    Tensor._new_raw = spy
    try:
        a = Tensor([0.5, 1.5, 2.5])
        _ = a.sigmoid()
        _ = a.pow(2.0)
        _ = a.clamp(0.0, 3.0)
        _ = a.max()
    finally:
        Tensor._new_raw = real
    for op in ("sigmoid", "pow", "clamp", "max"):
        assert calls.count(op) == 1, f"{op} _new_raw calls: {calls}"
    print("test_sigmoid_pow_clamp_max_use_new_raw OK")


def test_sigmoid_values_unchanged():
    # Values and grads are the old ones: the forward array is the
    # same C conversion __init__ did, and the backward still
    # closes over the float64 list.
    x = Tensor([-2.0, -0.5, 0.0, 0.5, 2.0], requires_grad=True)
    s = x.sigmoid()
    _close(_flat(s), [1.0 / (1.0 + math.exp(2.0)),
                      1.0 / (1.0 + math.exp(0.5)), 0.5,
                      1.0 / (1.0 + math.exp(-0.5)),
                      1.0 / (1.0 + math.exp(-2.0))])
    s.sum().backward()
    _close(_flat(x.grad), [0.1049936, 0.2350037, 0.25,
                           0.2350037, 0.1049936], tol=1e-5)
    print("test_sigmoid_values_unchanged OK")


if __name__ == "__main__":
    test_unary_fwd_c_matches_python()
    test_unary_grads_c_matches_python()
    test_unary_fwd_errors()
    test_unary_zero_size()
    test_unary_forward_uses_c_kernel()
    test_unary_backward_uses_c_kernel()
    test_unary_c_python_parity()
    test_unary_grads_recompute_from_input()
    test_unary_tensor_errors()
    test_unary_gradcheck()
    test_max_gradcheck()
    test_sigmoid_pow_clamp_max_use_new_raw()
    test_sigmoid_values_unchanged()
    print("13/13 Day 30 tests passed")
