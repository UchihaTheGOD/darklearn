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


# -- matmul_t (transpose-free A @ B.T) ---------------------------------------

def _rand_2d(rows, cols, seed):
    import random
    rng = random.Random(seed)
    return [[rng.uniform(-1.0, 1.0) for _ in range(cols)]
            for _ in range(rows)]


def _flat(t):
    return [float(x) for row in t.tolist() for x in
            (row if isinstance(row, list) else [row])]


def test_matmul_t_forward():
    for (m, k, n, seed) in [(2, 3, 4, 0), (1, 5, 1, 1), (4, 4, 4, 2),
                            (3, 2, 5, 3), (5, 1, 3, 4)]:
        a = Tensor(_rand_2d(m, k, seed), requires_grad=True)
        b = Tensor(_rand_2d(n, k, seed + 100), requires_grad=True)
        new = a.matmul_t(b)
        old = a @ b.T
        assert new._op == "matmul_t"
        assert new.shape == (m, n)
        _close(_flat(new), _flat(old), tol=1e-6)


def test_matmul_t_grads():
    for (m, k, n, seed) in [(2, 3, 4, 0), (3, 2, 5, 3)]:
        a_vals = _rand_2d(m, k, seed)
        b_vals = _rand_2d(n, k, seed + 100)
        a1 = Tensor(a_vals, requires_grad=True)
        b1 = Tensor(b_vals, requires_grad=True)
        a1.matmul_t(b1).sum().backward()
        a2 = Tensor(a_vals, requires_grad=True)
        b2 = Tensor(b_vals, requires_grad=True)
        (a2 @ b2.T).sum().backward()
        _close(_flat(a1.grad), _flat(a2.grad), tol=1e-5)
        _close(_flat(b1.grad), _flat(b2.grad), tol=1e-5)
    # gradcheck (1-d input reshaped inside, as in Day 14's fan-out test).
    w = Tensor([[2.0, 0.5, -1.0]])
    assert gradcheck(lambda t: t.reshape((1, 3)).matmul_t(w).sum(),
                     Tensor([1.0, 2.0, 3.0], requires_grad=True))


def test_matmul_t_linear_parity():
    # Same seed -> same weights: the Linear forward (matmul_t) must
    # match the old formula x @ W.T + b in values and in grads.
    from darklearn import Linear
    x_vals = _rand_2d(2, 4, 7)
    lin1 = Linear(4, 3, seed=1)
    lin2 = Linear(4, 3, seed=1)
    x1 = Tensor(x_vals, requires_grad=True)
    x2 = Tensor(x_vals, requires_grad=True)
    y1 = lin1(x1)
    y2 = x2 @ lin2.weight.T + lin2.bias
    _close(_flat(y1), _flat(y2), tol=1e-6)
    y1.sum().backward()
    y2.sum().backward()
    _close(_flat(lin1.weight.grad), _flat(lin2.weight.grad), tol=1e-5)
    _close(_flat(lin1.bias.grad), _flat(lin2.bias.grad), tol=1e-5)
    _close(_flat(x1.grad), _flat(x2.grad), tol=1e-5)


def test_matmul_t_sdpa_parity():
    # SDPA (now matmul_t inside) vs the same math written out with
    # @ and .T — values and grads must match, causal or not.
    import math
    from darklearn import scaled_dot_product_attention
    for causal in (False, True):
        q_vals = _rand_2d(4, 6, 11)
        k_vals = _rand_2d(4, 6, 12)
        v_vals = _rand_2d(4, 5, 13)
        q1 = Tensor(q_vals, requires_grad=True)
        k1 = Tensor(k_vals, requires_grad=True)
        v1 = Tensor(v_vals, requires_grad=True)
        out1 = scaled_dot_product_attention(q1, k1, v1, causal=causal)
        q2 = Tensor(q_vals, requires_grad=True)
        k2 = Tensor(k_vals, requires_grad=True)
        v2 = Tensor(v_vals, requires_grad=True)
        scores = (q2 @ k2.T) * (1.0 / math.sqrt(6))
        if causal:
            mask = [0.0 if c <= r else -1e9
                    for r in range(4) for c in range(4)]
            scores = scores + Tensor(mask, shape=(4, 4))
        out2 = scores.softmax(dim=-1) @ v2
        _close(_flat(out1), _flat(out2), tol=1e-5)
        out1.sum().backward()
        out2.sum().backward()
        _close(_flat(q1.grad), _flat(q2.grad), tol=1e-4)
        _close(_flat(k1.grad), _flat(k2.grad), tol=1e-4)
        _close(_flat(v1.grad), _flat(v2.grad), tol=1e-4)


def _graph_ops(node, seen=None):
    if seen is None:
        seen = set()
    if id(node) in seen:
        return set()
    seen.add(id(node))
    ops = {node._op}
    for p in node._prev:
        ops |= _graph_ops(p, seen)
    return ops


def test_matmul_t_builds_no_transpose_node():
    # The point of matmul_t: no "transpose" node anywhere in the graph.
    a = Tensor(_rand_2d(2, 3, 0), requires_grad=True)
    b = Tensor(_rand_2d(4, 3, 1), requires_grad=True)
    out = a.matmul_t(b)
    assert "transpose" not in _graph_ops(out)
    from darklearn import Linear
    lin = Linear(4, 3, seed=1)
    x = Tensor(_rand_2d(2, 4, 2), requires_grad=True)
    assert "transpose" not in _graph_ops(lin(x))


def test_matmul_t_errors():
    a = Tensor(_rand_2d(2, 3, 0))
    b = Tensor(_rand_2d(4, 3, 1))
    c = Tensor(_rand_2d(4, 2, 2))
    try:
        _ = a.matmul_t(c)
    except ValueError:
        pass
    else:
        raise AssertionError("matmul_t with k mismatch must raise")
    try:
        _ = Tensor([1.0, 2.0]).matmul_t(Tensor([1.0, 2.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("matmul_t on 1-d tensors must raise")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All Day 15 tests passed.")
