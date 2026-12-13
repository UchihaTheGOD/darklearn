"""Day 28 tests (Month 6 — _new takes ownership of fresh arrays,
C mul forward for broadcast + scalar, iterative topo build,
in-place narrow scatter).

    python3 tests/test_day28.py

Runs with plain ``python3`` (no pytest needed), like the other
day files.
"""

import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darklearn import Tensor
from darklearn import tensor as tensor_mod
from darklearn.autograd import gradcheck


def _close(a, b, tol=1e-5):
    assert len(a) == len(b), f"length {len(a)} vs {len(b)}"
    for x, y in zip(a, b):
        assert abs(x - y) <= tol, f"{x} vs {y} (tol {tol})"


# -- _new takes ownership of a fresh array (slice 2) ------------------------

def test_new_takes_ownership_of_fresh_array():
    # The C-kernel forward sites pass a fresh array('f') to _new;
    # _new must take it over, not copy it — mutating the passed
    # array afterwards changes the Tensor (proves no copy).
    parent = Tensor([1.0, 2.0], shape=(2,), requires_grad=True)
    arr = array("f", [3.0, 4.0, 5.0, 6.0])
    out = parent._new(arr, (2, 2), (parent,), "add", lambda: None)
    assert out.shape == (2, 2)
    assert out.requires_grad
    assert out._prev == (parent,)
    assert out._op == "add"
    arr[0] = 99.0
    assert out._data[0] == 99.0, "expected _new to alias the array"
    print("test_new_takes_ownership_of_fresh_array OK")


def test_new_list_still_copies():
    # Lists keep the old path: __init__ copies, so mutating the
    # list afterwards must not touch the Tensor.
    parent = Tensor([1.0, 2.0], shape=(2,), requires_grad=True)
    flat = [3.0, 4.0, 5.0, 6.0]
    out = parent._new(flat, (2, 2), (parent,), "add", lambda: None)
    flat[0] = 99.0
    assert out._data[0] == 3.0, "expected _new(list) to copy"
    print("test_new_list_still_copies OK")


def test_new_array_grads_parity_and_gradcheck():
    # C-path forwards (add / mul / matmul_t) through _new(array)
    # must give the same values and grads as the Python path, and
    # gradcheck must pass — the _new change is construction-only.
    old = tensor_mod._C_AVAILABLE
    try:
        a = Tensor([1.0, 2.0, 3.0, 4.0], shape=(2, 2),
                   requires_grad=True)
        b = Tensor([0.5, -1.0, 2.0, 0.25], shape=(2, 2),
                   requires_grad=True)
        w = Tensor([1.0, 0.5, -0.5, 2.0], shape=(2, 2),
                   requires_grad=True)
        results = {}
        for use_c in (True, False):
            # Only True when the C core is actually built.
            tensor_mod._C_AVAILABLE = use_c and old
            for t in (a, b, w):
                t.zero_grad()
            loss = ((a + b) * w).matmul_t(w).sum()
            loss.backward()
            results[use_c] = (list(a.grad._data), list(b.grad._data),
                              list(w.grad._data), loss.item())
        _close(results[True][0], results[False][0])
        _close(results[True][1], results[False][1])
        _close(results[True][2], results[False][2])
        assert results[True][3] == results[False][3]
    finally:
        tensor_mod._C_AVAILABLE = old
    # Gradcheck on a C-path op through _new(array): same-shape mul
    # with the second operand fixed (gradcheck takes one tensor).
    x = Tensor([0.3, -0.7, 1.1, 0.2], shape=(2, 2), requires_grad=True)
    y = Tensor([0.9, 0.4, -0.2, 1.3], shape=(2, 2))
    assert gradcheck(lambda a: (a * y).sum(), x)
    print("test_new_array_grads_parity_and_gradcheck OK")


# -- C mul forward: broadcast + scalar (slice 3) ---------------------------

def test_mul_forward_uses_c_kernel():
    # Scalar mul -> (n, 1, 2), (m, n) * (n,) broadcast -> (m, n, 2),
    # reversed (n,) * (m, n) -> (m, n, 2) with the operands swapped
    # into the kernel's (matrix, row) order. A spy counts the calls.
    from darklearn import darkcore as dc
    if not dc.C_AVAILABLE:
        print("SKIP test_mul_forward_uses_c_kernel (C core not built)")
        return
    calls = []
    real = tensor_mod._broadcast_op_c

    def spy(a, b, rows, cols, op):
        calls.append((rows, cols, op, list(a)[:1], list(b)[:1]))
        return real(a, b, rows, cols, op)

    tensor_mod._broadcast_op_c = spy
    try:
        x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        b = Tensor([10.0, 20.0, 30.0])
        _ = x * 2.0           # scalar: rows=6, cols=1
        _ = x * b             # broadcast: rows=2, cols=3
        _ = b * x             # reversed: rows=2, cols=3, operands swapped
    finally:
        tensor_mod._broadcast_op_c = real
    assert calls == [(6, 1, 2, [1.0], [2.0]),
                     (2, 3, 2, [1.0], [10.0]),
                     (2, 3, 2, [1.0], [10.0])], \
        f"broadcast_op calls wrong: {calls}"
    print("test_mul_forward_uses_c_kernel OK")


def test_mul_forward_parity_and_gradcheck():
    # Every mul case gives the same values and grads on the C path
    # and the Python path; gradcheck passes on the broadcast case.
    old = tensor_mod._C_AVAILABLE
    try:
        cases = []
        a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        b = Tensor([2.0, 3.0, 4.0], requires_grad=True)
        c = Tensor([[0.5, -1.0, 2.0], [1.5, 0.25, -0.5]],
                   requires_grad=True)
        for use_c in (True, False):
            tensor_mod._C_AVAILABLE = use_c and old
            for t in (a, b, c):
                t.zero_grad()
            (a * b).sum().backward()
            vals = (list((a * b)._data), list(a.grad._data),
                    list(b.grad._data))
            a.zero_grad()
            b.zero_grad()
            (b * a).sum().backward()
            vals += (list((b * a)._data), list(a.grad._data),
                     list(b.grad._data))
            a.zero_grad()
            b.zero_grad()
            (a * 2.5).sum().backward()
            vals += (list((a * 2.5)._data), list(a.grad._data))
            a.zero_grad()
            (a * c).sum().backward()
            vals += (list((a * c)._data), list(a.grad._data),
                     list(c.grad._data))
            cases.append(vals)
        for x, y in zip(cases[0], cases[1]):
            _close(x, y)
    finally:
        tensor_mod._C_AVAILABLE = old
    # Gradcheck on the broadcast case (second operand fixed).
    x = Tensor([[0.3, -0.7, 1.1], [0.2, 0.9, -0.4]], requires_grad=True)
    b = Tensor([1.5, 0.5, -2.0])
    assert gradcheck(lambda t: (t * b).sum(), x)
    print("test_mul_forward_parity_and_gradcheck OK")


def test_mul_toggle_between_forward_and_backward():
    # The safety case for the lazy expansion lists: forward with C
    # on, toggle C off, backward must still give the right grads
    # (the fallback builds the lists itself). Same for the reversed
    # orientation, whose backward is always the Python path.
    old = tensor_mod._C_AVAILABLE
    if not old:
        print("SKIP test_mul_toggle_between_forward_and_backward "
              "(C core not built)")
        return
    try:
        a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        b = Tensor([2.0, 3.0, 4.0], requires_grad=True)
        out = a * b
        tensor_mod._C_AVAILABLE = False
        out.sum().backward()
        _close(list(a.grad._data), [2.0, 3.0, 4.0, 2.0, 3.0, 4.0])
        _close(list(b.grad._data), [5.0, 7.0, 9.0])
        a.zero_grad()
        b.zero_grad()
        tensor_mod._C_AVAILABLE = True
        out2 = b * a
        tensor_mod._C_AVAILABLE = False
        out2.sum().backward()
        _close(list(a.grad._data), [2.0, 3.0, 4.0, 2.0, 3.0, 4.0])
        _close(list(b.grad._data), [5.0, 7.0, 9.0])
    finally:
        tensor_mod._C_AVAILABLE = old
    print("test_mul_toggle_between_forward_and_backward OK")


def test_mul_zero_size():
    # Empty tensors: scalar mul and broadcast mul must not crash
    # on either path (the C kernel gets rows=0).
    old = tensor_mod._C_AVAILABLE
    try:
        for use_c in (True, False):
            tensor_mod._C_AVAILABLE = use_c and old
            x = Tensor([], shape=(0,), requires_grad=True)
            _close(list((x * 2.0)._data), [])
            a = Tensor([], shape=(0, 3), requires_grad=True)
            b = Tensor([1.0, 2.0, 3.0], requires_grad=True)
            _close(list((a * b)._data), [])
    finally:
        tensor_mod._C_AVAILABLE = old
    print("test_mul_zero_size OK")


if __name__ == "__main__":
    test_new_takes_ownership_of_fresh_array()
    test_new_list_still_copies()
    test_new_array_grads_parity_and_gradcheck()
    test_mul_forward_uses_c_kernel()
    test_mul_forward_parity_and_gradcheck()
    test_mul_toggle_between_forward_and_backward()
    test_mul_zero_size()
    print("day28 tests OK")
