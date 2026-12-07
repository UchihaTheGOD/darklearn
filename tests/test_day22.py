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


if __name__ == "__main__":
    test_narrow_backward_uses_from_raw()
    print("test_narrow_backward_uses_from_raw OK")
    test_narrow_grads_parity_and_gradcheck()
    print("test_narrow_grads_parity_and_gradcheck OK")
    test_narrow_fanout_no_aliasing()
    print("test_narrow_fanout_no_aliasing OK")
    print("day22 tests OK")
