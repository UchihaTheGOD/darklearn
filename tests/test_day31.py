"""Day 31 tests (Month 6 — per-call machinery: _any_requires arity
fast path, direct _new_raw construction, narrow backward locals).

    python3 tests/test_day31.py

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


def _flat(t):
    return list(t._data)


# -- _any_requires (slice 1) -------------------------------------------------

def test_any_requires_arities():
    req = Tensor([1.0], requires_grad=True)
    plain = Tensor([1.0])
    f = tensor_mod._any_requires
    assert f(()) is False
    assert f((req,)) is True
    assert f((plain,)) is False
    assert f((req, plain)) is True
    assert f((plain, req)) is True
    assert f((plain, plain)) is False
    # cat's n-parent case keeps the genexpr path.
    assert f((plain, plain, req)) is True
    assert f((plain, plain, plain)) is False
    # A list of parents works too (len + indexing only).
    assert f([plain, req]) is True
    print("test_any_requires_arities OK")


def test_any_requires_returns_real_bool():
    # The old any(...) coerced to bool; the fast path must too,
    # even if a user assigned a truthy non-bool.
    t = Tensor([1.0])
    t.requires_grad = 1
    assert tensor_mod._any_requires((t,)) is True
    t.requires_grad = 0
    assert tensor_mod._any_requires((t, Tensor([1.0]))) is False
    print("test_any_requires_returns_real_bool OK")


def test_requires_propagation_through_ops():
    req = Tensor([1.0, 2.0], requires_grad=True)
    plain = Tensor([3.0, 4.0])
    assert (req + plain).requires_grad is True
    assert (plain + req).requires_grad is True
    assert (plain + plain).requires_grad is False
    assert req.relu().requires_grad is True
    assert plain.relu().requires_grad is False
    # cat: 3 parents, requires only on the last one.
    out = Tensor.cat([plain, plain, req])
    assert out.requires_grad is True
    assert _flat(out) == [3.0, 4.0, 3.0, 4.0, 1.0, 2.0]
    print("test_requires_propagation_through_ops OK")


# -- direct _new_raw construction (slice 2) ----------------------------------

def test_new_raw_direct_construction():
    parent = Tensor([1.0, 2.0], requires_grad=True)
    data = array("f", [5.0, 6.0])
    bw = lambda: None
    out = parent._new_raw(data, (2,), (parent,), "probe", bw)
    # Ownership: the exact array object, not a copy.
    assert out._data is data
    assert out.shape == (2,)
    assert out.requires_grad is True
    assert out.grad is None
    assert out._grad_shared is False
    assert out._prev == (parent,)
    assert out._op == "probe"
    assert out._backward is bw
    plain = Tensor([1.0])
    out2 = plain._new_raw(array("f", [7.0]), (1,), (plain,),
                          "probe", bw)
    assert out2.requires_grad is False
    print("test_new_raw_direct_construction OK")


def test_from_raw_defaults_unchanged():
    # _from_raw stays for grad leaves: leaf defaults are final.
    data = array("f", [1.0, 2.0, 3.0])
    t = Tensor._from_raw(data, (3,))
    assert t._data is data
    assert t.shape == (3,)
    assert t.requires_grad is False
    assert t.grad is None
    assert t._grad_shared is False
    assert t._prev == ()
    assert t._op == ""
    assert t._backward() is None
    print("test_from_raw_defaults_unchanged OK")


def test_new_list_path_still_works():
    # _new with a list (not array) still goes through __init__.
    req = Tensor([1.0], requires_grad=True)
    out = req._new([9.0], (1,), (req,), "probe", lambda: None)
    assert _flat(out) == [9.0] and out.requires_grad is True
    assert out._prev == (req,) and out._op == "probe"
    print("test_new_list_path_still_works OK")


# -- narrow backward machinery (slice 3) -------------------------------------

def test_narrow_backward_is_the_real_closure():
    # No placeholder lambda: _backward is _bw1/_bw2 from birth.
    x = Tensor.randn((8, 16), seed=1, requires_grad=True)
    assert x.narrow(1, 4, 4)._backward.__name__ == "_bw2"
    y = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    assert y.narrow(0, 1, 2)._backward.__name__ == "_bw1"
    print("test_narrow_backward_is_the_real_closure OK")


def _narrow_case(use_c):
    old = tensor_mod._C_AVAILABLE
    tensor_mod._C_AVAILABLE = use_c and old
    try:
        # 2-d, dim 1 (the epoch shape: head split).
        x = Tensor.randn((8, 16), seed=1, requires_grad=True)
        out = x.narrow(1, 4, 4)
        assert out.shape == (8, 4)
        for r in range(8):
            assert _flat(out)[r * 4:(r + 1) * 4] == \
                _flat(x)[r * 16 + 4:r * 16 + 8]
        out.sum().backward()
        g = _flat(x.grad)
        for r in range(8):
            assert g[r * 16:r * 16 + 4] == [0.0] * 4
            assert g[r * 16 + 4:r * 16 + 8] == [1.0] * 4
            assert g[r * 16 + 8:(r + 1) * 16] == [0.0] * 8
        # 2-d, dim 0 (row block).
        x2 = Tensor.randn((8, 16), seed=2, requires_grad=True)
        x2.narrow(0, 2, 3).sum().backward()
        g2 = _flat(x2.grad)
        assert g2[:2 * 16] == [0.0] * 32
        assert g2[2 * 16:5 * 16] == [1.0] * 48
        assert g2[5 * 16:] == [0.0] * 48
        # 1-d.
        y = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
        out_y = y.narrow(0, 1, 2)
        assert _flat(out_y) == [2.0, 3.0]
        out_y.sum().backward()
        assert _flat(y.grad) == [0.0, 1.0, 1.0, 0.0]
    finally:
        tensor_mod._C_AVAILABLE = old


def test_narrow_values_and_grads_c():
    _narrow_case(use_c=True)
    print("test_narrow_values_and_grads_c OK")


def test_narrow_values_and_grads_python():
    _narrow_case(use_c=False)
    print("test_narrow_values_and_grads_python OK")


def test_narrow_no_grad_cases():
    # No requires_grad: backward is a no-op, grad stays None.
    x = Tensor.randn((4, 8), seed=3)
    out = x.narrow(1, 2, 2)
    assert out.requires_grad is False
    out.sum().backward()
    assert x.grad is None
    # Calling the closure with no upstream grad must not crash.
    y = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    y.narrow(0, 0, 2)._backward()
    assert y.grad is None
    # Zero-length narrow: empty out, all-zero grad.
    z = Tensor([1.0, 2.0], requires_grad=True)
    out_z = z.narrow(0, 1, 0)
    assert out_z.shape == (0,)
    out_z.sum().backward()
    assert _flat(z.grad) == [0.0, 0.0]
    print("test_narrow_no_grad_cases OK")


def test_narrow_gradcheck():
    x = Tensor.randn((3, 5), seed=4, requires_grad=True)
    assert gradcheck(lambda t: (t.narrow(1, 1, 3) * 2).sum(), x)
    y = Tensor.randn((6,), seed=5, requires_grad=True)
    assert gradcheck(lambda t: (t.narrow(0, 2, 3) * 2).sum(), y)
    print("test_narrow_gradcheck OK")


def test_machinery_gradcheck_ops():
    # Ops through _new/_new_raw still gradcheck end to end.
    x = Tensor.randn((4, 4), seed=6, requires_grad=True)
    assert gradcheck(lambda t: (t * t + t).relu().sum(), x)
    print("test_machinery_gradcheck_ops OK")


def test_getitem_backward_machinery():
    # Day 31 slice 6: the 804-call _bw2 was getitem's, not narrow's.
    x = Tensor.randn((8, 16), seed=7, requires_grad=True)
    row = x[3]
    assert row.shape == (16,) and row._backward.__name__ == "_bw2"
    assert _flat(row) == _flat(x)[3 * 16:4 * 16]
    row.sum().backward()
    g = _flat(x.grad)
    assert g[:3 * 16] == [0.0] * 48
    assert g[3 * 16:4 * 16] == [1.0] * 16
    assert g[4 * 16:] == [0.0] * 64
    y = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    assert y[-1]._backward.__name__ == "_bw1"
    y[1].backward()
    assert _flat(y.grad) == [0.0, 1.0, 0.0]
    print("test_getitem_backward_machinery OK")


def test_gather_rows_backward_machinery():
    e = Tensor.randn((10, 4), seed=8, requires_grad=True)
    out = e.gather_rows([2, 2, 5])
    assert out.shape == (3, 4) and out._backward.__name__ == "_bw"
    out.sum().backward()
    # Row used twice gets the sum of both grads.
    assert [list(e.grad._data)[i * 4] for i in range(10)] == \
        [0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    print("test_gather_rows_backward_machinery OK")


if __name__ == "__main__":
    test_any_requires_arities()
    test_any_requires_returns_real_bool()
    test_requires_propagation_through_ops()
    test_new_raw_direct_construction()
    test_from_raw_defaults_unchanged()
    test_new_list_path_still_works()
    test_narrow_backward_is_the_real_closure()
    test_narrow_values_and_grads_c()
    test_narrow_values_and_grads_python()
    test_narrow_no_grad_cases()
    test_narrow_gradcheck()
    test_machinery_gradcheck_ops()
    test_getitem_backward_machinery()
    test_gather_rows_backward_machinery()
    print("14/14 Day 31 tests passed")
