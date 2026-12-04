"""Day 19 tests (Month 6 — C mul grads, C accumulation, tape leaf
construction, deep-MLP tape profile).

    python3 tests/test_day19.py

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


# -- C elementwise-mul grads (slice 1) ------------------------------------

def test_c_mul_grads_match():
    # The C mul-grad kernel (one call for G * B and G * A) matches
    # hand-computed products on 1-d, 2-d and scalar shapes, and
    # returns empty grads for n = 0.
    if not dc.C_AVAILABLE:
        print("SKIP test_c_mul_grads_match (C core not built)")
        return
    g = array("f", [1.0, -2.0, 0.5])
    a = array("f", [2.0, 3.0, -4.0])
    b = array("f", [0.5, -1.0, 2.0])
    ga, gb = dc.mul_grads_c(g, a, b, 3)
    _close(ga, [0.5, 2.0, 1.0])
    _close(gb, [2.0, -6.0, -2.0])
    # 2-d flat (4 elements) + a 0-d scalar case.
    g2 = array("f", [1.0, 2.0, 3.0, 4.0])
    a2 = array("f", [1.0, 0.0, -1.0, 2.0])
    b2 = array("f", [5.0, 5.0, 5.0, 5.0])
    ga2, gb2 = dc.mul_grads_c(g2, a2, b2, 4)
    _close(ga2, [5.0, 10.0, 15.0, 20.0])
    _close(gb2, [1.0, 0.0, -3.0, 8.0])
    ga0, gb0 = dc.mul_grads_c(array("f"), array("f"), array("f"), 0)
    assert len(ga0) == 0 and len(gb0) == 0
    print("test_c_mul_grads_match OK")


def test_mul_backward_uses_c_grads():
    # Same grads through the public op whether the C path or the
    # Python fallback runs, and the C path is actually taken when
    # the core is built (a spy counts the kernel calls).
    if not dc.C_AVAILABLE:
        print("SKIP test_mul_backward_uses_c_grads (C core not built)")
        return
    a = Tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]], requires_grad=True)
    b = Tensor([[0.5, -1.0, 2.0], [3.0, 1.0, -0.5]], requires_grad=True)
    calls = []
    real = tensor_mod._mul_grads_c

    def spy(g, av, bv, n):
        calls.append(n)
        return real(g, av, bv, n)

    tensor_mod._mul_grads_c = spy
    try:
        (a * b).sum().backward()
    finally:
        tensor_mod._mul_grads_c = real
    assert calls == [6], f"C mul_grads not called once: {calls}"
    _close(list(a.grad._data), [0.5, -1.0, 2.0, 3.0, 1.0, -0.5])
    _close(list(b.grad._data), [1.0, 2.0, 3.0, -1.0, 0.5, 2.0])
    # Same grads with the Python fallback forced on.
    a2 = Tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]], requires_grad=True)
    b2 = Tensor([[0.5, -1.0, 2.0], [3.0, 1.0, -0.5]], requires_grad=True)
    tensor_mod._C_AVAILABLE = False
    try:
        (a2 * b2).sum().backward()
    finally:
        tensor_mod._C_AVAILABLE = True
    _close(list(a2.grad._data), list(a.grad._data))
    _close(list(b2.grad._data), list(b.grad._data))
    # gradcheck exercises _bw end to end (C path, core built).
    assert gradcheck(lambda t: (t.reshape((1, 3)) * Tensor(
        [[2.0, -1.0, 0.5]])).sum(),
        Tensor([1.0, -2.0, 3.0], requires_grad=True))
    print("test_mul_backward_uses_c_grads OK")


def test_mul_broadcast_keeps_python_path():
    # (m, n) * (n,) row broadcast: shapes differ, so the C kernel
    # must not run (its contract is same-shape only) — the Python
    # path still gives the right grads, including the row reduction
    # for the broadcast operand.
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    b = Tensor([2.0, -1.0, 0.5], requires_grad=True)
    (a * b).sum().backward()
    _close(list(a.grad._data), [2.0, -1.0, 0.5, 2.0, -1.0, 0.5])
    _close(list(b.grad._data), [5.0, 7.0, 9.0])  # column sums
    # One-sided: only the other operand requires grad.
    a2 = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b2 = Tensor([[2.0, 0.0], [1.0, -1.0]], requires_grad=True)
    (a2 * b2).sum().backward()
    assert a2.grad is None
    _close(list(b2.grad._data), [1.0, 2.0, 3.0, 4.0])
    print("test_mul_broadcast_keeps_python_path OK")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)}/{len(tests)} Day 19 tests PASS")
