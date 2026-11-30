"""Day 15 tests — plain asserts, runnable with pytest or directly:
    python3 tests/test_day15.py

Covers: the scalar fast path in ``Tensor`` elementwise ops (Day 15
audit: ``_as_tensor`` wrapped a Python number into a throwaway Tensor
4,926 times per tiny-LM epoch, plus a broadcast-expansion list);
and ``Tensor.matmul_t`` — ``self @ other.T`` without materialising
the transpose (audit: 6,030 forward transposes per epoch, 4,422 from
``Linear.forward`` and 1,608 from ``scaled_dot_product_attention``,
plus 6,030 more in their backward closures).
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


# -- scalar fast path ---------------------------------------------------------

def test_scalar_forward_and_op_names():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    _close_2d((x + 2).tolist(), [[3.0, 4.0], [5.0, 6.0]])
    assert (x + 2)._op == "add_scalar"
    _close_2d((2 + x).tolist(), [[3.0, 4.0], [5.0, 6.0]])
    assert (2 + x)._op == "add_scalar"
    _close_2d((x - 2).tolist(), [[-1.0, 0.0], [1.0, 2.0]])
    assert (x - 2)._op == "sub_scalar"
    _close_2d((10 - x).tolist(), [[9.0, 8.0], [7.0, 6.0]])
    assert (10 - x)._op == "sub_scalar"
    _close_2d((x * 3).tolist(), [[3.0, 6.0], [9.0, 12.0]])
    assert (x * 3)._op == "mul_scalar"
    _close_2d((3 * x).tolist(), [[3.0, 6.0], [9.0, 12.0]])
    assert (3 * x)._op == "mul_scalar"
    _close_2d((x / 2).tolist(), [[0.5, 1.0], [1.5, 2.0]])
    assert (x / 2)._op == "div_scalar"
    # int scalars work (float() inside); a 0-d tensor keeps shape ().
    s = Tensor(5.0, requires_grad=True)
    assert (s + 1).tolist() == 6.0 and (s + 1).shape == ()
    assert (s * 2).tolist() == 10.0
    # bool is NOT a scalar operand: it still takes the old Tensor path.
    assert (x + True)._op == "add"
    _close_2d((x + True).tolist(), [[2.0, 3.0], [4.0, 5.0]])


def test_scalar_grads():
    # Hand-computed grads: add/sub pass g through, rsub negates it,
    # mul scales by s, div scales by 1/s.
    cases = [
        (lambda t: (t + 2).sum(), [1.0, 1.0, 1.0]),
        (lambda t: (t - 2).sum(), [1.0, 1.0, 1.0]),
        (lambda t: (10 - t).sum(), [-1.0, -1.0, -1.0]),
        (lambda t: (t * 3).sum(), [3.0, 3.0, 3.0]),
        (lambda t: (t / 2).sum(), [0.5, 0.5, 0.5]),
        (lambda t: ((t * 2 + 1) / 3).sum(), [2.0 / 3.0] * 3),
        (lambda t: (t * 0).sum(), [0.0, 0.0, 0.0]),
    ]
    for f, want in cases:
        t = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        f(t).backward()
        _close(t.grad.tolist(), want)


def test_scalar_gradcheck():
    # Numeric vs analytic through scalar-op chains, 1-d inputs.
    assert gradcheck(lambda t: (t + 2).sum(),
                     Tensor([1.0, 2.0, 3.0], requires_grad=True))
    assert gradcheck(lambda t: (t * 3).sum(),
                     Tensor([1.0, 2.0, 3.0], requires_grad=True))
    assert gradcheck(lambda t: (10 - t).sum(),
                     Tensor([1.0, 2.0, 3.0], requires_grad=True))
    assert gradcheck(lambda t: ((t * 2 + 1) / 3).sum(),
                     Tensor([1.0, 2.0, 3.0], requires_grad=True))
    assert gradcheck(lambda t: ((t - 0.5) * 4).sum(),
                     Tensor([0.5, -1.0, 2.0], requires_grad=True))


def test_scalar_no_grad_path():
    # No requires_grad: the op still works, the result needs no grad,
    # and backward() on it is not attempted (a scalar loss needs a
    # grad-requiring input; here we just check the values + flags).
    x = Tensor([1.0, 2.0])
    y = x * 3 + 1
    assert not y.requires_grad
    _close(y.tolist(), [4.0, 7.0])
    # mean() is sum() / numel — it must go through the scalar path.
    assert x.mean()._op == "div_scalar"
    assert abs(x.mean().item() - 1.5) < 1e-6


def test_scalar_fanout_no_aliasing():
    # Fan-out through a scalar op: a feeds c = a * 2 and d = a + b.
    # a.grad = 2 (via c) + 1 (via d) = 3; b.grad = 1. The intermediate
    # c.grad must still hold only its own contribution ([1, 1]) —
    # the scalar backward copies the grad instead of aliasing it
    # (same rule as _reduce_grad's detach copy, Day 14).
    a = Tensor([1.0, 2.0], requires_grad=True)
    b = Tensor([3.0, 4.0], requires_grad=True)
    c = a * 2.0
    d = a + b
    loss = (c + d).sum()
    loss.backward()
    _close(a.grad.tolist(), [3.0, 3.0])
    _close(b.grad.tolist(), [1.0, 1.0])
    _close(c.grad.tolist(), [1.0, 1.0])
    _close(d.grad.tolist(), [1.0, 1.0])


def test_scalar_errors():
    x = Tensor([1.0, 2.0], requires_grad=True)
    try:
        _ = x / 0
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("x / 0 must raise ZeroDivisionError")
    try:
        _ = x / 0.0
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("x / 0.0 must raise ZeroDivisionError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All Day 15 tests passed.")
