"""Day 23 tests (Month 6 — C broadcast-add, fused Tensor GELU,
``__getitem__._bw`` via ``_from_raw``, C scalar-mul grads).

    python3 tests/test_day23.py

Runs with plain ``python3`` (no pytest needed), like the other
day files.
"""

import math
import random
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
    """Nested tolist() flattened to one list of floats."""
    out = []
    for row in t.tolist():
        if isinstance(row, list):
            out.extend(float(v) for v in row)
        else:
            out.append(float(row))
    return out


# -- C broadcast elementwise op (slice 1) ----------------------------------

def _py_broadcast_op(a, b, rows, cols, op):
    """Reference out[i] = a[i] OP b[i % cols] in Python doubles."""
    out = []
    for i in range(rows * cols):
        av, bv = a[i], b[i % cols]
        if op == 0:
            out.append(av + bv)
        elif op == 1:
            out.append(av - bv)
        else:
            out.append(av * bv)
    return out


def test_c_broadcast_op_matches():
    # Kernel vs the Python formula — hand values, random values,
    # same-shape (rows=1) and bias-add (rows>1), all three ops,
    # and the zero-size case. Double arithmetic in C, stored
    # float32, so results match to float32 rounding.
    if not dc.C_AVAILABLE:
        print("SKIP test_c_broadcast_op_matches (C core not built)")
        return
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    b = [10.0, 20.0, 30.0]
    for op, want in [(0, [11.0, 22.0, 33.0, 14.0, 25.0, 36.0]),
                     (1, [-9.0, -18.0, -27.0, -6.0, -15.0, -24.0]),
                     (2, [10.0, 40.0, 90.0, 40.0, 100.0, 180.0])]:
        got = list(dc.broadcast_op_c(array("f", a), array("f", b),
                                     2, 3, op))
        _close(got, want)
    # Same-shape is rows=1, cols=n.
    got = list(dc.broadcast_op_c(array("f", a),
                                 array("f", [1.0] * 6), 1, 6, 0))
    _close(got, [v + 1.0 for v in a])
    # Random values, both shapes.
    rng = random.Random(23)
    for (rows, cols) in [(1, 64), (8, 16), (8, 384)]:
        a = [rng.uniform(-3, 3) for _ in range(rows * cols)]
        b = [rng.uniform(-3, 3) for _ in range(cols)]
        for op in (0, 1, 2):
            got = list(dc.broadcast_op_c(array("f", a), array("f", b),
                                         rows, cols, op))
            _close(got, _py_broadcast_op(a, b, rows, cols, op), tol=1e-6)
    # Zero-size inputs return empty bytes.
    got = list(dc.broadcast_op_c(array("f", []), array("f", []),
                                 0, 0, 0))
    assert got == []
    # Bad op raises; C-unavailable raises (toggle the module flag).
    try:
        dc.broadcast_op_c(array("f", a), array("f", b), 2, 3, 3)
        raise AssertionError("op 3 did not raise")
    except ValueError:
        pass
    dc.C_AVAILABLE = False
    try:
        dc.broadcast_op_c(array("f", a), array("f", b), 2, 3, 0)
        raise AssertionError("missing C core did not raise")
    except RuntimeError:
        pass
    finally:
        dc.C_AVAILABLE = True
    print("test_c_broadcast_op_matches OK")


def test_broadcast_add_forward_and_grads():
    # (m, n) + (n,) add/sub forward values and grads: the bias grad
    # is the column sums, the matrix grad passes the upstream grad
    # through. Same-shape add/sub/mul forward + grads, and a
    # gradcheck on the row-broadcast add (via a reshape inside the
    # checked function, as in the Day 14/15 gradcheck tests).
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    b = Tensor([10.0, 20.0, 30.0], requires_grad=True)
    (x + b).sum().backward()
    _close(_flat(x.grad), [1.0] * 6)
    _close(_flat(b.grad), [2.0, 2.0, 2.0])
    x.zero_grad()
    b.zero_grad()
    (x - b).sum().backward()
    _close(_flat(x.grad), [1.0] * 6)
    _close(_flat(b.grad), [-2.0, -2.0, -2.0])
    # Same-shape mul forward + grads (the C forward path).
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    c = Tensor([[2.0, 0.5], [-1.0, 3.0]], requires_grad=True)
    (a * c).sum().backward()
    _close(_flat(a.grad), [2.0, 0.5, -1.0, 3.0])
    _close(_flat(c.grad), [1.0, 2.0, 3.0, 4.0])
    # Gradcheck on the row-broadcast add.
    row = Tensor([0.5, -1.0, 2.0])
    assert gradcheck(lambda v: (v.reshape((2, 3)) + row).sum(),
                     Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                            requires_grad=True))
    print("test_broadcast_add_forward_and_grads OK")


def test_broadcast_add_uses_c_kernel():
    # The add/sub forward takes the C path when the core is built
    # (a spy counts the kernel calls, with the rows/cols/op it was
    # given), the same-shape mul forward takes it too, and the
    # (n,) + (m, n) orientation does NOT (it keeps the Python path).
    if not dc.C_AVAILABLE:
        print("SKIP test_broadcast_add_uses_c_kernel (C core not built)")
        return
    calls = []
    real = tensor_mod._broadcast_op_c

    def spy(a, b, rows, cols, op):
        calls.append((rows, cols, op))
        return real(a, b, rows, cols, op)

    tensor_mod._broadcast_op_c = spy
    try:
        x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        b = Tensor([10.0, 20.0, 30.0])
        _ = x + b
        _ = x - b
        a = Tensor([[1.0, 2.0], [3.0, 4.0]])
        c = Tensor([[2.0, 0.5], [-1.0, 3.0]])
        _ = a * c
        _ = a + c
        _ = b + x  # reverse orientation: Python path, no call
    finally:
        tensor_mod._broadcast_op_c = real
    assert calls == [(2, 3, 0), (2, 3, 1), (1, 4, 2), (1, 4, 0)], \
        f"broadcast_op calls wrong: {calls}"
    print("test_broadcast_add_uses_c_kernel OK")


def test_broadcast_add_python_path_parity():
    # C path vs Python fallback give the same values and grads,
    # and the cases that keep the Python path (reverse orientation,
    # 0-d operand) still work with the C core built.
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    b = Tensor([10.0, 20.0, 30.0], requires_grad=True)
    (x + b).sum().backward()
    c_vals = _flat(x + b)
    c_bgrad = _flat(b.grad)
    x.zero_grad()
    b.zero_grad()
    tensor_mod._C_AVAILABLE = False
    try:
        (x + b).sum().backward()
        _close(_flat(x + b), c_vals)
        _close(_flat(b.grad), c_bgrad)
        # Reverse orientation: (n,) + (m, n) — Python path either way.
        r = b + x
        _close(_flat(r), [11.0, 22.0, 33.0, 14.0, 25.0, 36.0])
        # 0-d operand: matrix + scalar Tensor.
        s = Tensor(5.0)
        _close(_flat(x + s), [6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
        _close(_flat(s + x), [6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
    finally:
        tensor_mod._C_AVAILABLE = True
    print("test_broadcast_add_python_path_parity OK")


# -- fused Tensor.gelu() (slice 2) -----------------------------------------

def _composed_gelu(x):
    """The old seven-op GELU composition (nn.GELU before Day 23)."""
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + (c * (x + 0.044715 * (x ** 3))).tanh())


def test_tensor_gelu_forward_matches_composed():
    # Fused op vs the old composition — hand values and random
    # values, C path and Python path (toggle _C_AVAILABLE).
    vals = [0.5, -1.0, 1.5, 0.0, -2.5, 2.5, 3.0, -3.0]
    x = Tensor(vals)
    _close(_flat(x.gelu()), _flat(_composed_gelu(x)), tol=1e-6)
    rng = random.Random(23)
    for n in (8, 64, 512):
        v = [rng.uniform(-3, 3) for _ in range(n)]
        a = Tensor(v)
        b = Tensor(v)
        _close(_flat(a.gelu()), _flat(_composed_gelu(b)), tol=1e-6)
    # Python path (C off) matches too.
    tensor_mod._C_AVAILABLE = False
    try:
        a = Tensor(vals)
        _close(_flat(a.gelu()), _flat(_composed_gelu(Tensor(vals))),
               tol=1e-6)
    finally:
        tensor_mod._C_AVAILABLE = True
    print("test_tensor_gelu_forward_matches_composed OK")


def test_tensor_gelu_grads():
    # Grads match the composed GELU's grads, and a gradcheck passes
    # on the fused op (C path and Python path).
    vals = [0.5, -1.0, 1.5, 0.0, -2.5, 2.5]
    a = Tensor(vals, requires_grad=True)
    b = Tensor(vals, requires_grad=True)
    a.gelu().sum().backward()
    _composed_gelu(b).sum().backward()
    _close(_flat(a.grad), _flat(b.grad), tol=1e-6)
    assert gradcheck(lambda v: v.gelu().sum(),
                     Tensor(vals, requires_grad=True))
    tensor_mod._C_AVAILABLE = False
    try:
        assert gradcheck(lambda v: v.gelu().sum(),
                         Tensor(vals, requires_grad=True))
    finally:
        tensor_mod._C_AVAILABLE = True
    print("test_tensor_gelu_grads OK")


def test_tensor_gelu_uses_c_kernel():
    # Forward takes the C gelu_fwd call and backward the C
    # gelu_grads call when the core is built (spies count them).
    if not dc.C_AVAILABLE:
        print("SKIP test_tensor_gelu_uses_c_kernel (C core not built)")
        return
    fwd_calls, bwd_calls = [], []
    real_fwd = tensor_mod._gelu_fwd_c
    real_bwd = tensor_mod._gelu_grads_c

    def spy_fwd(x, n):
        fwd_calls.append(n)
        return real_fwd(x, n)

    def spy_bwd(g, x, t, n):
        bwd_calls.append(n)
        return real_bwd(g, x, t, n)

    tensor_mod._gelu_fwd_c = spy_fwd
    tensor_mod._gelu_grads_c = spy_bwd
    try:
        x = Tensor([0.5, -1.0, 1.5, 0.0], requires_grad=True)
        x.gelu().sum().backward()
    finally:
        tensor_mod._gelu_fwd_c = real_fwd
        tensor_mod._gelu_grads_c = real_bwd
    assert fwd_calls == [4], f"gelu forward did not call gelu_fwd: {fwd_calls}"
    assert bwd_calls == [4], f"gelu backward did not call gelu_grads: {bwd_calls}"
    print("test_tensor_gelu_uses_c_kernel OK")


def test_nn_gelu_uses_tensor_gelu():
    # nn.GELU is the fused op now: same values as the old
    # composition, and it still trains (the Day 2 module test
    # covers the training shape; here the values are pinned).
    from darklearn.nn import GELU
    vals = [0.5, -1.0, 1.5, 0.0]
    _close(_flat(GELU()(Tensor(vals))),
           _flat(_composed_gelu(Tensor(vals))), tol=1e-6)
    x = Tensor(vals, requires_grad=True)
    GELU()(x).sum().backward()
    _close(_flat(x.grad),
           [0.86737, -0.082964, 1.127711, 0.5], tol=1e-5)
    print("test_nn_gelu_uses_tensor_gelu OK")


# -- __getitem__._bw via _from_raw (slice 3) -------------------------------

def test_getitem_backward_uses_from_raw():
    # After a getitem backward, the stored grad is a _from_raw
    # Tensor (its _backward is the shared no-op) — no
    # Tensor.__init__ ran in the backward closure. Grads are the
    # scatter: the upstream grad in the sliced row/element, zeros
    # elsewhere.
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    (a[1] * 2.0).sum().backward()
    assert a.grad._backward is tensor_mod._noop_backward
    _close(_flat(a.grad), [0.0, 0.0, 0.0, 2.0, 2.0, 2.0])
    b = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    (b[2] * 3.0).sum().backward()
    assert b.grad._backward is tensor_mod._noop_backward
    _close(_flat(b.grad), [0.0, 0.0, 3.0, 0.0])
    print("test_getitem_backward_uses_from_raw OK")


def test_getitem_grads_parity_and_gradcheck():
    # Hand-computed grads for both getitem shapes, and a gradcheck
    # on each (the 1-d case returns a 0-d tensor, which gradcheck
    # accepts as scalar).
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    (a[0] * Tensor([2.0, -1.0, 0.5])).sum().backward()
    _close(_flat(a.grad), [2.0, -1.0, 0.5, 0.0, 0.0, 0.0])
    assert gradcheck(
        lambda v: v.reshape((2, 3))[1].sum(),
        Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], requires_grad=True))
    assert gradcheck(lambda v: v[2],
                     Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True))
    print("test_getitem_grads_parity_and_gradcheck OK")


# -- C scalar-mul / scalar-div grads (slice 4) ------------------------------

def test_c_scalar_grad_matches():
    # Kernel vs the Python list comps — hand values, random values,
    # both ops, and the zero-size case. Double arithmetic in C,
    # stored float32, so results match to float32 rounding.
    if not dc.C_AVAILABLE:
        print("SKIP test_c_scalar_grad_matches (C core not built)")
        return
    g = [1.0, 2.0, -3.0, 0.5, -0.25]
    _close(list(dc.scalar_grad_c(array("f", g), 2.0, len(g), 0)),
           [2.0, 4.0, -6.0, 1.0, -0.5])
    _close(list(dc.scalar_grad_c(array("f", g), 2.0, len(g), 1)),
           [0.5, 1.0, -1.5, 0.25, -0.125])
    rng = random.Random(23)
    for n in (8, 64, 512):
        gv = [rng.uniform(-2, 2) for _ in range(n)]
        s = rng.uniform(0.5, 3.0)
        _close(list(dc.scalar_grad_c(array("f", gv), s, n, 0)),
               [v * s for v in gv], tol=1e-6)
        _close(list(dc.scalar_grad_c(array("f", gv), s, n, 1)),
               [v / s for v in gv], tol=1e-6)
    assert list(dc.scalar_grad_c(array("f", []), 2.0, 0, 0)) == []
    try:
        dc.scalar_grad_c(array("f", g), 2.0, len(g), 2)
        raise AssertionError("op 2 did not raise")
    except ValueError:
        pass
    dc.C_AVAILABLE = False
    try:
        dc.scalar_grad_c(array("f", g), 2.0, len(g), 0)
        raise AssertionError("missing C core did not raise")
    except RuntimeError:
        pass
    finally:
        dc.C_AVAILABLE = True
    print("test_c_scalar_grad_matches OK")


def test_scalar_grad_backward_uses_c_kernel():
    # The scalar mul/div backward takes the C path when the core
    # is built (a spy counts the kernel calls, with the op it was
    # given), and dividing by a zero scalar still raises
    # ZeroDivisionError instead of returning inf.
    if not dc.C_AVAILABLE:
        print("SKIP test_scalar_grad_backward_uses_c_kernel "
              "(C core not built)")
        return
    calls = []
    real = tensor_mod._scalar_grad_c

    def spy(g, s, n, op):
        calls.append((s, n, op))
        return real(g, s, n, op)

    tensor_mod._scalar_grad_c = spy
    try:
        x = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
        (x * 2.0).sum().backward()
        x.zero_grad()
        (x / 4.0).sum().backward()
    finally:
        tensor_mod._scalar_grad_c = real
    assert calls == [(2.0, 4, 0), (4.0, 4, 1)], \
        f"scalar_grad calls wrong: {calls}"
    try:
        (Tensor([1.0, 2.0]) / 0.0).sum().backward()
        raise AssertionError("x / 0.0 did not raise")
    except ZeroDivisionError:
        pass
    print("test_scalar_grad_backward_uses_c_kernel OK")


def test_scalar_grads_parity_and_gradcheck():
    # C path vs Python fallback give the same grads, and gradchecks
    # pass on both scalar ops.
    vals = [0.5, -1.0, 1.5, 0.0]
    a = Tensor(vals, requires_grad=True)
    (a * 2.5).sum().backward()
    c_grad = _flat(a.grad)
    a.zero_grad()
    (a / 2.5).sum().backward()
    c_div = _flat(a.grad)
    a.zero_grad()
    tensor_mod._C_AVAILABLE = False
    try:
        (a * 2.5).sum().backward()
        _close(_flat(a.grad), c_grad)
        a.zero_grad()
        (a / 2.5).sum().backward()
        _close(_flat(a.grad), c_div)
    finally:
        tensor_mod._C_AVAILABLE = True
    assert gradcheck(lambda v: (v * 2.5).sum(),
                     Tensor(vals, requires_grad=True))
    assert gradcheck(lambda v: (v / 2.5).sum(),
                     Tensor(vals, requires_grad=True))
    print("test_scalar_grads_parity_and_gradcheck OK")


if __name__ == "__main__":
    test_c_broadcast_op_matches()
    test_broadcast_add_forward_and_grads()
    test_broadcast_add_uses_c_kernel()
    test_broadcast_add_python_path_parity()
    test_tensor_gelu_forward_matches_composed()
    test_tensor_gelu_grads()
    test_tensor_gelu_uses_c_kernel()
    test_nn_gelu_uses_tensor_gelu()
    test_getitem_backward_uses_from_raw()
    test_getitem_grads_parity_and_gradcheck()
    test_c_scalar_grad_matches()
    test_scalar_grad_backward_uses_c_kernel()
    test_scalar_grads_parity_and_gradcheck()
    print("day23 tests OK")
