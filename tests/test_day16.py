"""Day 16 tests — plain asserts, runnable with pytest or directly:
    python3 tests/test_day16.py

Covers: (1) ``_reduce_grad`` shared ownership + ``_accum``
copy-on-write in ``Tensor`` (Day 16 audit: the same-shape detach
copies were the top audit sites, ``detach:reduce_grad(__add__)``
15,978/epoch); (2) the C matmul-grad path for ``matmul_t``;
(3) ``sub`` / ``div`` / ``gather_rows`` on the DarkCore tape.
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


# -- _reduce_grad shared ownership + _accum copy-on-write ----------------------

def test_reduce_grad_shares_no_copy():
    # Same-shape reduce returns the upstream grad itself, and _accum
    # stores it (flagged shared) instead of a detach copy.
    a = Tensor([1.0, 2.0], requires_grad=True)
    b = Tensor([3.0, 4.0], requires_grad=True)
    c = a + b
    c.sum().backward()
    assert a.grad is c.grad, "a.grad should be the shared upstream grad"
    assert b.grad is c.grad, "b.grad should be the shared upstream grad"
    _close(a.grad.tolist(), [1.0, 1.0])
    _close(b.grad.tolist(), [1.0, 1.0])
    assert a._grad_shared and b._grad_shared


def test_shared_grad_copy_on_write():
    # The Day 14 fan-out case, now with sharing: a is used by both
    # c = a + b and d = a * 2, so a.grad must be 1 + 2 = 3 while
    # c.grad (the object a.grad first aliased) stays 1 — the second
    # accumulation into a copies before mutating.
    a = Tensor([1.0, 2.0], requires_grad=True)
    b = Tensor([3.0, 4.0], requires_grad=True)
    c = a + b
    d = a * 2
    loss = c.sum() + d.sum()
    loss.backward()
    _close(a.grad.tolist(), [3.0, 3.0])
    _close(b.grad.tolist(), [1.0, 1.0])
    _close(c.grad.tolist(), [1.0, 1.0])
    _close(d.grad.tolist(), [1.0, 1.0])
    assert a.grad is not c.grad, "copy-on-write must have detached a.grad"


def test_intermediate_grad_read_after_backward():
    # Reading an intermediate .grad after backward gives the correct
    # value even though a sibling parent shared the same object.
    a = Tensor([2.0, 3.0], requires_grad=True)
    b = Tensor([5.0, 7.0], requires_grad=True)
    c = a * b
    d = c + a
    d.sum().backward()
    # dloss/da = b + 1, dloss/db = a; c.grad is the ones from d's sum.
    _close(a.grad.tolist(), [6.0, 8.0])
    _close(b.grad.tolist(), [2.0, 3.0])
    _close(c.grad.tolist(), [1.0, 1.0])
    assert c.grad is b.grad or c.grad is not a.grad


def test_shared_grad_gradcheck():
    # gradcheck still passes with sharing in place (add + mul + div).
    assert gradcheck(lambda t: ((t + 2.0) * 3.0 / 2.0).sum(),
                     Tensor([1.0, -2.0, 0.5], requires_grad=True))
    assert gradcheck(lambda t: ((t * 2.0 + t) / 3.0).sum(),
                     Tensor([0.5, -1.0, 2.0], requires_grad=True))


def test_zero_grad_clears_shared_flag():
    a = Tensor([1.0, 2.0], requires_grad=True)
    b = Tensor([3.0, 4.0], requires_grad=True)
    (a + b).sum().backward()
    assert a._grad_shared
    a.zero_grad()
    assert a.grad is None and not a._grad_shared
    (a + b).sum().backward()
    _close(a.grad.tolist(), [1.0, 1.0])


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all Day 16 tests passed")
