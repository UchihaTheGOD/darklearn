"""Day 20 tests (Month 6 — C matmul grads for the fused-linear-ReLU
backward, C forward + backward for plain ``Tensor.__matmul__``,
hardened isolated timings in the tape profilers).

    python3 tests/test_day20.py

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


# -- C matmul grads for the fused-linear-ReLU backward (slice 1) -----------

def _fused_grads(x_vals, w_vals, b_vals, x_shape, w_shape):
    """Run one fused layer + sum backward on a fresh tape.

    Returns (out_list, x_grad, w_grad, b_grad) as plain lists.
    """
    tape = dc.Tape()
    x = tape.leaf(x_vals, shape=x_shape)
    w = tape.leaf(w_vals, shape=w_shape)
    b = tape.leaf(b_vals, shape=(w_shape[0],))
    out = dc.fused_linear_relu(x, w, b)
    out.sum().backward()
    flat = [v for row in out.tolist() for v in row]
    return (flat, list(x.grad), list(w.grad), list(b.grad))


def test_fused_backward_matches_python():
    # Same grads through the public op whether the C path or the
    # Python fallback runs (toggle dc.C_AVAILABLE), on a case with
    # a dead ReLU row and a live one, and on a random case.
    import random
    rng = random.Random(20)
    cases = [
        # Hand-computed: x (2,3), w (2,3), b (2,); forward
        # [[0, 6.5], [1.5, 0.5]] (row 0 col 0 is dead at -1.5).
        ([1.0, 2.0, 3.0, 0.0, 1.0, -1.0],
         [1.0, 0.0, -1.0, 0.0, 2.0, 1.0], [0.5, -0.5], (2, 3), (2, 3)),
        ([rng.uniform(-1, 1) for _ in range(64 * 16)],
         [rng.uniform(-0.5, 0.5) for _ in range(16 * 16)],
         [rng.uniform(-0.5, 0.5) for _ in range(16)], (64, 16), (16, 16)),
    ]
    for x_vals, w_vals, b_vals, x_shape, w_shape in cases:
        out_c, gx_c, gw_c, gb_c = _fused_grads(
            x_vals, w_vals, b_vals, x_shape, w_shape)
        dc.C_AVAILABLE = False
        try:
            out_p, gx_p, gw_p, gb_p = _fused_grads(
                x_vals, w_vals, b_vals, x_shape, w_shape)
        finally:
            dc.C_AVAILABLE = True
        _close(out_c, out_p)
        _close(gx_c, gx_p)
        _close(gw_c, gw_p)
        _close(gb_c, gb_p)
    # Hand values for the first case: d = [[0, 1], [1, 1]] (the
    # masked upstream grad), grad_x = d @ W, grad_w = d.T @ x,
    # grad_b = column sums of d.
    out, gx, gw, gb = _fused_grads(
        [1.0, 2.0, 3.0, 0.0, 1.0, -1.0],
        [1.0, 0.0, -1.0, 0.0, 2.0, 1.0], [0.5, -0.5], (2, 3), (2, 3))
    _close(out, [0.0, 6.5, 1.5, 0.5])
    _close(gx, [0.0, 2.0, 1.0, 1.0, 2.0, 0.0])
    _close(gw, [0.0, 1.0, -1.0, 1.0, 3.0, 2.0])
    _close(gb, [1.0, 2.0])
    print("test_fused_backward_matches_python OK")


def test_fused_backward_uses_c_grads():
    # The fused backward takes the C path when the core is built
    # (a spy counts the matmul_t_grads calls — exactly one per
    # fused record), and gives the hand-computed grads.
    if not dc.C_AVAILABLE:
        print("SKIP test_fused_backward_uses_c_grads (C core not built)")
        return
    calls = []
    real = dc.matmul_t_grads_c

    def spy(g, a, b, m, k, n):
        calls.append((m, k, n))
        return real(g, a, b, m, k, n)

    dc.matmul_t_grads_c = spy
    try:
        out, gx, gw, gb = _fused_grads(
            [1.0, 2.0, 3.0, 0.0, 1.0, -1.0],
            [1.0, 0.0, -1.0, 0.0, 2.0, 1.0], [0.5, -0.5], (2, 3), (2, 3))
    finally:
        dc.matmul_t_grads_c = real
    assert calls == [(2, 3, 2)], \
        f"fused backward did not call matmul_t_grads once: {calls}"
    _close(gx, [0.0, 2.0, 1.0, 1.0, 2.0, 0.0])
    _close(gw, [0.0, 1.0, -1.0, 1.0, 3.0, 2.0])
    _close(gb, [1.0, 2.0])
    print("test_fused_backward_uses_c_grads OK")


def test_fused_backward_partial_grads():
    # Only some operands require grad: the C path must still give
    # the right grads (and no grad) for the others — the kernel
    # computes both, the caller accumulates only what is needed.
    tape = dc.Tape()
    x = tape.leaf([1.0, 2.0, 3.0, 0.0, 1.0, -1.0], shape=(2, 3))
    w = dc.CoreTensor([1.0, 0.0, -1.0, 0.0, 2.0, 1.0], shape=(2, 3))
    b = tape.leaf([0.5, -0.5], shape=(2,))
    dc.fused_linear_relu(x, w, b).sum().backward()
    _close(list(x.grad), [0.0, 2.0, 1.0, 1.0, 2.0, 0.0])
    _close(list(b.grad), [1.0, 2.0])
    assert w.grad is None
    print("test_fused_backward_partial_grads OK")


# -- C forward + backward for plain Tensor.__matmul__ (slice 2) ------------

def _matmul_py(a, b, m, k, n):
    """Reference A @ B in Python doubles, stored as float32."""
    out = []
    for i in range(m):
        for j in range(n):
            s = 0.0
            for k2 in range(k):
                s += a[i * k + k2] * b[k2 * n + j]
            out.append(s)
    return [float(array("f", [v])[0]) for v in out]


def test_c_matmul_fwd_matches():
    # The new matmul_fwd kernel matches the Python loops to float32
    # rounding (double accumulation in k order), including a 0-size
    # dim — unlike the tiled matmul kernel, which accumulates in
    # float32 and drifts ~1e-3 at n=128.
    if not dc.C_AVAILABLE:
        print("SKIP test_c_matmul_fwd_matches (C core not built)")
        return
    import random
    rng = random.Random(20)
    for (m, k, n) in [(1, 1, 1), (2, 3, 4), (8, 16, 16), (8, 16, 384)]:
        a = [rng.uniform(-1, 1) for _ in range(m * k)]
        b = [rng.uniform(-1, 1) for _ in range(k * n)]
        out_c = dc.matmul_fwd_c(array("f", a), array("f", b), m, k, n)
        _close(list(out_c), _matmul_py(a, b, m, k, n), tol=1e-5)
    # Hand-computed 2x3 @ 3x2.
    out = dc.matmul_fwd_c(array("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                          array("f", [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
                          2, 3, 2)
    _close(list(out), [58.0, 64.0, 139.0, 154.0])
    # Zero-size dim returns empty bytes (a is (0, 3), b is (3, 2)).
    out0 = dc.matmul_fwd_c(array("f"), array("f", [1.0] * 6), 0, 3, 2)
    assert len(out0) == 0
    print("test_c_matmul_fwd_matches OK")


def test_matmul_forward_uses_c():
    # The forward of ``a @ b`` takes the C path when the core is
    # built (a spy counts the kernel calls) and matches the Python
    # loops on the same values.
    if not dc.C_AVAILABLE:
        print("SKIP test_matmul_forward_uses_c (C core not built)")
        return
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = Tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
    calls = []
    real = tensor_mod._matmul_fwd_c

    def spy(av, bv, m, k, n):
        calls.append((m, k, n))
        return real(av, bv, m, k, n)

    tensor_mod._matmul_fwd_c = spy
    try:
        out = a @ b
    finally:
        tensor_mod._matmul_fwd_c = real
    assert calls == [(2, 3, 2)], \
        f"matmul forward did not call matmul_fwd once: {calls}"
    _close(out.tolist()[0] + out.tolist()[1], [58.0, 64.0, 139.0, 154.0])
    print("test_matmul_forward_uses_c OK")


def test_matmul_backward_uses_c_grads():
    # Same grads through the public op whether the C path or the
    # Python fallback runs, and the C path is actually taken when
    # the core is built (a spy counts the kernel calls).
    if not dc.C_AVAILABLE:
        print("SKIP test_matmul_backward_uses_c_grads (C core not built)")
        return
    a = Tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]], requires_grad=True)
    b = Tensor([[0.5, -1.0], [2.0, 3.0], [1.0, -0.5]], requires_grad=True)
    calls = []
    real = tensor_mod._matmul_grads_c

    def spy(g, av, bv, m, k, n):
        calls.append((m, k, n))
        return real(g, av, bv, m, k, n)

    tensor_mod._matmul_grads_c = spy
    try:
        (a @ b).sum().backward()
    finally:
        tensor_mod._matmul_grads_c = real
    assert calls == [(2, 3, 2)], \
        f"matmul backward did not call matmul_grads once: {calls}"
    # Hand-computed with upstream ones: grad_A = ones @ B.T,
    # grad_B = A.T @ ones.
    _close(list(a.grad._data), [-0.5, 5.0, 0.5, -0.5, 5.0, 0.5])
    _close(list(b.grad._data), [0.0, 0.0, 2.5, 2.5, 5.0, 5.0])
    # Same grads with the Python fallback forced on.
    a2 = Tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]], requires_grad=True)
    b2 = Tensor([[0.5, -1.0], [2.0, 3.0], [1.0, -0.5]], requires_grad=True)
    tensor_mod._C_AVAILABLE = False
    try:
        (a2 @ b2).sum().backward()
    finally:
        tensor_mod._C_AVAILABLE = True
    _close(list(a2.grad._data), list(a.grad._data))
    _close(list(b2.grad._data), list(b.grad._data))
    # gradcheck exercises _bw end to end (C path, core built).
    assert gradcheck(lambda t: (t.reshape((1, 3)) @ Tensor(
        [[2.0, -1.0], [0.5, 1.0], [1.0, 0.0]])).sum(),
        Tensor([1.0, -2.0, 3.0], requires_grad=True))
    print("test_matmul_backward_uses_c_grads OK")


def test_sdpa_mha_use_c_matmul():
    # The two plain-matmul sites Day 19's profile blamed — SDPA's
    # ``weights @ v`` and the MHA out-projection's
    # ``head @ W_out-block`` — go through the C forward + grads
    # now, with the same grads as the Python fallback.
    if not dc.C_AVAILABLE:
        print("SKIP test_sdpa_mha_use_c_matmul (C core not built)")
        return
    from darklearn import MultiHeadAttention, scaled_dot_product_attention
    import random
    rng = random.Random(20)
    q = Tensor([[rng.uniform(-1, 1) for _ in range(4)] for _ in range(3)],
               requires_grad=True)
    k = Tensor([[rng.uniform(-1, 1) for _ in range(4)] for _ in range(3)],
               requires_grad=True)
    v = Tensor([[rng.uniform(-1, 1) for _ in range(4)] for _ in range(3)],
               requires_grad=True)
    fwd_calls = []
    real_fwd = tensor_mod._matmul_fwd_c

    def spy_fwd(av, bv, m, k, n):
        fwd_calls.append((m, k, n))
        return real_fwd(av, bv, m, k, n)

    bwd_calls = []
    real_bwd = tensor_mod._matmul_grads_c

    def spy_bwd(g, av, bv, m, k, n):
        bwd_calls.append((m, k, n))
        return real_bwd(g, av, bv, m, k, n)

    tensor_mod._matmul_fwd_c = spy_fwd
    tensor_mod._matmul_grads_c = spy_bwd
    try:
        scaled_dot_product_attention(q, k, v).sum().backward()
    finally:
        tensor_mod._matmul_fwd_c = real_fwd
        tensor_mod._matmul_grads_c = real_bwd
    # SDPA does q @ k.T via matmul_t (not counted here) and
    # weights @ v via plain __matmul__: one C forward + one C
    # backward, (3,3) @ (3,4).
    assert fwd_calls == [(3, 3, 4)], f"SDPA fwd calls: {fwd_calls}"
    assert bwd_calls == [(3, 3, 4)], f"SDPA bwd calls: {bwd_calls}"
    q_grad, k_grad, v_grad = (list(q.grad._data), list(k.grad._data),
                             list(v.grad._data))
    # MHA: 2 heads, d_model 4 — per head one SDPA ``weights @ v``
    # (3,3) @ (3,2) and one out-projection matmul (3,2) @ (2,4);
    # backward runs them in reverse order. The Linear projections
    # use matmul_t, so they are not counted here.
    mha = MultiHeadAttention(4, 2, seed=20)
    x = Tensor([[rng.uniform(-1, 1) for _ in range(4)] for _ in range(3)],
               requires_grad=True)
    fwd_calls.clear()
    bwd_calls.clear()
    tensor_mod._matmul_fwd_c = spy_fwd
    tensor_mod._matmul_grads_c = spy_bwd
    try:
        mha(x).sum().backward()
    finally:
        tensor_mod._matmul_fwd_c = real_fwd
        tensor_mod._matmul_grads_c = real_bwd
    assert fwd_calls == [(3, 3, 2), (3, 2, 4), (3, 3, 2), (3, 2, 4)], \
        f"MHA plain-matmul fwd calls: {fwd_calls}"
    assert bwd_calls == [(3, 2, 4), (3, 3, 2), (3, 2, 4), (3, 3, 2)], \
        f"MHA plain-matmul bwd calls: {bwd_calls}"
    # Same grads with the Python fallback forced on.
    q2 = Tensor(q.tolist(), requires_grad=True)
    k2 = Tensor(k.tolist(), requires_grad=True)
    v2 = Tensor(v.tolist(), requires_grad=True)
    tensor_mod._C_AVAILABLE = False
    try:
        scaled_dot_product_attention(q2, k2, v2).sum().backward()
    finally:
        tensor_mod._C_AVAILABLE = True
    _close(list(q2.grad._data), q_grad)
    _close(list(k2.grad._data), k_grad)
    _close(list(v2.grad._data), v_grad)
    print("test_sdpa_mha_use_c_matmul OK")


if __name__ == "__main__":
    test_fused_backward_matches_python()
    test_fused_backward_uses_c_grads()
    test_fused_backward_partial_grads()
    test_c_matmul_fwd_matches()
    test_matmul_forward_uses_c()
    test_matmul_backward_uses_c_grads()
    test_sdpa_mha_use_c_matmul()
    print("day20 tests OK")
