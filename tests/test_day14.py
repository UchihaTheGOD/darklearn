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


def test_c_matmul_grads_match():
    # The C matmul-grad kernel (one call for G @ B.T and A.T @ G)
    # matches the Tensor engine's grads on square and ragged shapes,
    # and the tape's C path leaves a non-requiring parent untouched.
    from darklearn import darkcore as dc
    from darklearn.darkcore import CoreTensor, Tape
    if not dc.C_AVAILABLE:
        print("SKIP test_c_matmul_grads_match (C core not built)")
        return
    for (m, k, n) in [(2, 2, 3), (8, 16, 8), (5, 3, 7)]:
        a_data = Tensor.randn((m, k), seed=1).tolist()
        b_data = Tensor.randn((k, n), seed=2).tolist()
        a = Tensor(a_data, requires_grad=True)
        b = Tensor(b_data, requires_grad=True)
        ((a @ b).sum()).backward()
        tape = Tape()
        ac = tape.leaf(a_data)
        bc = tape.leaf(b_data)
        ((ac @ bc).sum()).backward()
        _close(ac.grad, a.grad._data, tol=1e-4)
        _close(bc.grad, b.grad._data, tol=1e-4)
        # One-sided: a plain (non-tape) parent needs no grad.
        tape2 = Tape()
        plain_a = CoreTensor(a_data)
        bc2 = tape2.leaf(b_data)
        ((plain_a @ bc2).sum()).backward()
        _close(bc2.grad, b.grad._data, tol=1e-4)
        assert plain_a.grad is None
    # Direct kernel check against the Python rows kernel's maths.
    from array import array
    g = array("f", [1, 2, 3, 4, 5, 6])
    a_arr = array("f", [1, 0, 2, 1])
    b_arr = array("f", [1, 2, 0, 1, 3, 1])
    ga, gb = dc.matmul_grads_c(g, a_arr, b_arr, 2, 2, 3)
    _close(list(ga), [5.0, 10.0, 14.0, 25.0], tol=1e-6)
    _close(list(gb), [9.0, 12.0, 15.0, 4.0, 5.0, 6.0], tol=1e-6)


def test_sgd_fused_matches_plain():
    # SGD(fused=True) — C core when built, else the Python fused loop
    # — takes the same steps as plain SGD: same maths, same result to
    # float32 rounding, in every (momentum, weight decay) combination.
    from darklearn import SGD
    for momentum, wd in [(0.9, 0.01), (0.0, 0.01), (0.9, 0.0),
                         (0.0, 0.0)]:
        def fresh():
            p = Tensor([1.0, -2.0, 0.5, 3.0, -0.5, 2.0],
                       requires_grad=True)
            p.grad = Tensor([0.3, -0.1, 0.2, -0.4, 0.1, -0.2])
            return p
        a, b = fresh(), fresh()
        oa = SGD([a], lr=0.1, momentum=momentum, weight_decay=wd)
        ob = SGD([b], lr=0.1, momentum=momentum, weight_decay=wd,
                 fused=True)
        for _ in range(5):
            oa.step()
            ob.step()
        _close(a.tolist(), b.tolist(), tol=1e-6)


def test_sgd_fused_state_dict():
    # The fused path keeps its velocity in _vel (plain lists), so a
    # state_dict round-trip resumes exactly where the run left off.
    from darklearn import SGD
    p = Tensor([1.0, -2.0], requires_grad=True)
    p.grad = Tensor([0.3, -0.1])
    opt = SGD([p], lr=0.1, momentum=0.9, weight_decay=0.01, fused=True)
    opt.step()
    opt.step()
    saved = opt.state_dict()
    q = Tensor(p.tolist(), requires_grad=True)
    q.grad = Tensor([0.3, -0.1])
    opt2 = SGD([q], lr=0.1, momentum=0.9, weight_decay=0.01, fused=True)
    opt2.load_state_dict(saved)
    opt.step()
    opt2.step()
    _close(p.tolist(), q.tolist(), tol=1e-6)
    # A param with no grad is skipped, fused or not.
    r = Tensor([1.0, 2.0], requires_grad=True)
    opt3 = SGD([r], lr=0.1, momentum=0.9, fused=True)
    opt3.step()
    _close(r.tolist(), [1.0, 2.0])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All Day 14 tests passed.")
