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


# -- C matmul grads for matmul_t ------------------------------------------------

def _matmul_t_grads_py(g, a, b, m, k, n):
    """Reference Python grads for C = A @ B.T (same loops as _bw)."""
    ga = [0.0] * (m * k)
    for i in range(m):
        for k2 in range(k):
            ga[i * k + k2] = sum(g[i * n + j] * b[j * k + k2]
                                 for j in range(n))
    gb = [0.0] * (n * k)
    for j in range(n):
        for k2 in range(k):
            gb[j * k + k2] = sum(g[i * n + j] * a[i * k + k2]
                                 for i in range(m))
    return ga, gb


def test_c_matmul_t_grads_match():
    from darklearn import C_AVAILABLE, matmul_t_grads_c
    if not C_AVAILABLE:
        print("SKIP test_c_matmul_t_grads_match (C core not built)")
        return
    import random
    rng = random.Random(16)
    for (m, k, n) in [(1, 1, 1), (2, 3, 4), (8, 16, 16), (8, 16, 384),
                      (5, 7, 3)]:
        g = [rng.uniform(-1, 1) for _ in range(m * n)]
        a = [rng.uniform(-1, 1) for _ in range(m * k)]
        b = [rng.uniform(-1, 1) for _ in range(n * k)]
        from array import array
        ga_c, gb_c = matmul_t_grads_c(array("f", g), array("f", a),
                                      array("f", b), m, k, n)
        ga_p, gb_p = _matmul_t_grads_py(g, a, b, m, k, n)
        _close(list(ga_c), ga_p, tol=1e-5)
        _close(list(gb_c), gb_p, tol=1e-5)


def test_matmul_t_backward_uses_c_grads():
    # Same grads through the public op whether the C path or the
    # Python fallback runs: compare against the reference loops and
    # against gradcheck (which exercises _bw end to end).
    from darklearn import C_AVAILABLE
    import random
    rng = random.Random(16)
    a = Tensor([[rng.uniform(-1, 1) for _ in range(4)] for _ in range(3)],
               requires_grad=True)
    b = Tensor([[rng.uniform(-1, 1) for _ in range(4)] for _ in range(5)],
               requires_grad=True)
    out = a.matmul_t(b)
    out.sum().backward()
    g = [1.0] * (3 * 5)
    ga_p, gb_p = _matmul_t_grads_py(g, list(a._data), list(b._data),
                                    3, 4, 5)
    _close(list(a.grad._data), ga_p, tol=1e-5)
    _close(list(b.grad._data), gb_p, tol=1e-5)
    assert gradcheck(lambda t: t.reshape((1, 3)).matmul_t(
        Tensor([[0.5, -1.0, 2.0], [1.0, 0.0, -0.5]])).sum(),
        Tensor([1.0, 2.0, 3.0], requires_grad=True))
    print(f"(C path {'on' if C_AVAILABLE else 'off'} for "
          f"test_matmul_t_backward_uses_c_grads)")


# -- CoreTensor sub / div -------------------------------------------------------

def _tape_gradcheck(fn, a_vals, b_vals, tol=1e-2):
    """Numeric vs analytic grads for a tape function of two leaves.

    ``fn(a, b)`` must return a scalar CoreTensor on a fresh Tape.
    Finite differences on each element of ``a`` and ``b``.
    """
    from darklearn.darkcore import CoreTensor, Tape
    eps = 1e-3

    def run(av, bv):
        tape = Tape()
        a = tape.leaf(list(av), shape=(len(av),))
        b = tape.leaf(list(bv), shape=(len(bv),))
        loss = fn(a, b)
        loss.backward()
        return loss.item(), list(a.grad), list(b.grad)

    val, ga, gb = run(a_vals, b_vals)
    for which in (0, 1):
        for i in range(len(a_vals) if which == 0 else len(b_vals)):
            up = list(a_vals) if which == 0 else list(b_vals)
            dn = list(up)
            up[i] += eps
            dn[i] -= eps
            vp, _, _ = run(up, b_vals) if which == 0 else run(a_vals, up)
            vm, _, _ = run(dn, b_vals) if which == 0 else run(a_vals, dn)
            num = (vp - vm) / (2 * eps)
            ana = ga[i] if which == 0 else gb[i]
            assert abs(ana - num) < tol, (
                f"grad mismatch leaf {which}[{i}]: analytic {ana}, "
                f"numeric {num}")


def test_core_sub_div_forward():
    from darklearn.darkcore import CoreTensor, Tape
    tape = Tape()
    a = tape.leaf([6.0, 8.0, 10.0])
    b = tape.leaf([2.0, 4.0, 5.0])
    _close((a - b).tolist(), [4.0, 4.0, 5.0])
    _close((a / b).tolist(), [3.0, 2.0, 2.0])
    _close((10.0 - a).tolist(), [4.0, 2.0, 0.0])
    _close((24.0 / a).tolist(), [4.0, 3.0, 2.4])
    _close((a - 1.0).tolist(), [5.0, 7.0, 9.0])
    _close((a / 2.0).tolist(), [3.0, 4.0, 5.0])
    # No tape: plain values still work.
    x = CoreTensor([6.0, 8.0])
    _close((x - 2.0).tolist(), [4.0, 6.0])
    _close((x / 2.0).tolist(), [3.0, 4.0])


def test_core_sub_div_grads():
    from darklearn.darkcore import CoreTensor, Tape
    tape = Tape()
    a = tape.leaf([6.0, 8.0])
    b = tape.leaf([2.0, 4.0])
    loss = ((a - b) / b).sum()
    loss.backward()
    # d/da = 1/b = [0.5, 0.25]; d/db = -(a/b + 1)/b ... via the chain:
    # loss = sum(a/b - 1), d/db = -a/b^2 = [-1.5, -0.5].
    _close(list(a.grad), [0.5, 0.25])
    _close(list(b.grad), [-1.5, -0.5])
    # Broadcast: (2, 2) minus a (2,) row.
    tape2 = Tape()
    m = tape2.leaf([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
    r = tape2.leaf([10.0, 20.0])
    ((m - r) / 2.0).sum().backward()
    _close(list(m.grad), [0.5, 0.5, 0.5, 0.5])
    _close(list(r.grad), [-1.0, -1.0])


def test_core_sub_div_gradcheck():
    _tape_gradcheck(lambda a, b: ((a - b) * (a - b)).sum(),
                    [1.0, 2.0, 3.0], [0.5, -1.0, 2.0])
    _tape_gradcheck(lambda a, b: (a / b).sum(),
                    [2.0, 3.0, 4.0], [1.0, 2.0, 0.5])
    _tape_gradcheck(lambda a, b: ((a - 1.0) / (b + 2.0)).sum(),
                    [1.5, 2.5], [0.5, 1.5])


def test_core_sub_div_errors():
    from darklearn.darkcore import CoreTensor, Tape
    tape = Tape()
    a = tape.leaf([1.0, 2.0])
    b = tape.leaf([0.0, 1.0])
    try:
        (a / b).tolist()
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("div by zero must raise ZeroDivisionError")
    try:
        (a - tape.leaf([1.0, 2.0, 3.0])).tolist()
    except ValueError:
        pass
    else:
        raise AssertionError("shape mismatch must raise ValueError")


# -- CoreTensor gather_rows ----------------------------------------------------

def test_core_gather_rows_forward_and_grad():
    from darklearn.darkcore import CoreTensor, Tape
    tape = Tape()
    w = tape.leaf([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], shape=(3, 2))
    out = w.gather_rows([2, 0, 2])
    _close_2d(out.tolist(), [[5.0, 6.0], [1.0, 2.0], [5.0, 6.0]])
    out.sum().backward()
    # Row 2 was gathered twice: its grad is 2 + 2; rows 0 and 1 get 1.
    _close(list(w.grad), [1.0, 1.0, 0.0, 0.0, 2.0, 2.0])
    # No tape: plain values still gather.
    x = CoreTensor([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
    _close_2d(x.gather_rows([1, 1]).tolist(), [[3.0, 4.0], [3.0, 4.0]])


def test_core_gather_rows_errors():
    from darklearn.darkcore import CoreTensor, Tape
    tape = Tape()
    w = tape.leaf([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
    for bad in ([2], [-1], [0, 5]):
        try:
            w.gather_rows(bad).tolist()
        except IndexError:
            pass
        else:
            raise AssertionError(f"gather_rows({bad}) must raise IndexError")
    v = tape.leaf([1.0, 2.0, 3.0])
    try:
        v.gather_rows([0]).tolist()
    except ValueError:
        pass
    else:
        raise AssertionError("gather_rows on 1-d must raise ValueError")


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all Day 16 tests passed")
