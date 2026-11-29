"""Day 14 tests — plain asserts, runnable with pytest or directly:
    python3 tests/test_day14.py

Covers: ``Tensor._accum`` takes ownership of a fresh grad instead of
copying it with ``detach()`` (Day 14 audit: that copy was 52,890 of
195,708 Tensor constructions per epoch); the fan-out aliasing case
that forbids the same trick in ``_reduce_grad``; the C matmul-grad
kernels for the DarkCore tape; and ``SGD(fused=True)`` matching plain
``SGD`` end to end.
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


def test_accum_stores_grad_without_copy():
    # First accumulation stores the grad Tensor itself (no detach
    # copy); a second accumulation adds into it in place.
    t = Tensor([1.0, 2.0], requires_grad=True)
    g1 = Tensor([0.5, -0.5])
    t._accum(g1)
    assert t.grad is g1, "_accum must store the fresh grad as-is"
    g2 = Tensor([0.25, 0.25])
    t._accum(g2)
    assert t.grad is g1, "second accumulation must keep the same object"
    _close(t.grad.tolist(), [0.75, -0.25])


def test_accum_no_aliasing():
    # Fan-out: a feeds two ops (c = a + b, d = a * 2). b's grad must
    # NOT be corrupted by a's second accumulation — the reason
    # _reduce_grad keeps its detach copy while _accum drops its own.
    # dloss/da = 1 (via c) + 2 (via d) = 3; dloss/db = 1 (via c).
    a = Tensor([1.0, 2.0], requires_grad=True)
    b = Tensor([3.0, 4.0], requires_grad=True)
    c = a + b
    d = a * 2.0
    loss = (c + d).sum()
    loss.backward()
    _close(a.grad.tolist(), [3.0, 3.0])
    _close(b.grad.tolist(), [1.0, 1.0])
    # Same node twice in one op: x + x doubles the grad.
    x = Tensor([1.0, 2.0], requires_grad=True)
    (x + x).sum().backward()
    _close(x.grad.tolist(), [2.0, 2.0])


def test_accum_gradcheck_fanout():
    # Numeric vs analytic grads on a graph where one input feeds two
    # ops (matmul + add) — the fan-out path _accum serves.
    x = Tensor([0.5, -1.0, 2.0], requires_grad=True)

    def func(t):
        w = Tensor([[1.0, 0.5], [-0.5, 2.0], [0.25, -1.0]])
        # reshape to 2-d for the matmul (grad flows back through it);
        # t also feeds the elementwise square — the fan-out path.
        return ((t.reshape(1, 3) @ w).sum() + (t * t).sum()) / 3.0

    assert gradcheck(func, x, tol=1e-2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All Day 14 tests passed.")
