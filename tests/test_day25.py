"""Day 25 tests (Month 6 — C layer_norm forward, C softmax grads,
C narrow scatter, C tape tanh / GELU forward).

    python3 tests/test_day25.py

Runs with plain ``python3`` (no pytest needed), like the other
day files.
"""

import math
import random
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


def _flat(t):
    return [v for row in t.tolist() for v in row] if len(t.shape) == 2 \
        else list(t.tolist())


def _layer_norm_py(xs, eps=1e-5):
    n = len(xs)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(x - mean) * inv for x in xs], inv


# -- C layer_norm forward (slice 1) ------------------------------------------

def test_c_layer_norm_fwd_matches():
    # Hand cases, then random vs the Python loops: out and x_hat
    # are the same normalised values, inv_std is per row.
    rows, cols = 2, 3
    x = [1.0, 2.0, 3.0, 0.5, -1.0, 2.0]
    out, xh, inv = dc.layer_norm_fwd_c(array("f", x), rows, cols, 1e-5)
    want_out, want_inv0 = _layer_norm_py(x[:3])
    want_out1, want_inv1 = _layer_norm_py(x[3:])
    _close(list(out), want_out + want_out1)
    _close(list(xh), want_out + want_out1)
    _close(list(inv), [want_inv0, want_inv1])
    # 1-d is rows=1.
    out1, _, inv1 = dc.layer_norm_fwd_c(array("f", [4.0, 4.0, 4.0]), 1, 3,
                                        1e-5)
    _close(list(out1), [0.0, 0.0, 0.0])
    # inv_std is ~316 here, so float32 rounding (~3e-5 at that
    # magnitude) needs a looser absolute tolerance than 1e-5.
    _close(list(inv1), [1.0 / math.sqrt(1e-5)], tol=1e-3)
    # Random shapes vs the Python loops.
    rng = random.Random(25)
    for rows, cols in ((8, 16), (8, 64), (1, 7), (5, 1)):
        x = [rng.uniform(-3, 3) for _ in range(rows * cols)]
        out, xh, inv = dc.layer_norm_fwd_c(array("f", x), rows, cols,
                                           1e-5)
        want = []
        want_inv = []
        for r in range(rows):
            w, iv = _layer_norm_py(x[r * cols:(r + 1) * cols])
            want += w
            want_inv.append(iv)
        _close(list(out), want, tol=1e-4)
        _close(list(xh), want, tol=1e-4)
        _close(list(inv), want_inv, tol=1e-4)
    print("test_c_layer_norm_fwd_matches OK")


def test_layer_norm_forward_uses_c_kernel():
    # The layer_norm forward calls layer_norm_fwd_c once per call
    # when the C core is built; the Python path is used when it is
    # not. Forward values and grads agree between the two paths
    # (the saved x_hat is float32 in the C path and double in the
    # Python path, so grads match to float32 rounding, ~1e-7).
    calls = []
    orig = tensor_mod._layer_norm_fwd_c

    def spy(x, rows, cols, eps):
        calls.append((rows, cols))
        return orig(x, rows, cols, eps)

    tensor_mod._layer_norm_fwd_c = spy
    try:
        a = Tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]], requires_grad=True)
        out = a.layer_norm()
        (out * Tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])).sum().backward()
        assert calls == [(2, 3)], f"kernel calls: {calls}"
        fwd_c, grad_c = out.tolist(), a.grad.tolist()
    finally:
        tensor_mod._layer_norm_fwd_c = orig

    tensor_mod._C_AVAILABLE = False
    try:
        b = Tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]], requires_grad=True)
        out2 = b.layer_norm()
        (out2 * Tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])).sum().backward()
        fwd_py, grad_py = out2.tolist(), b.grad.tolist()
    finally:
        tensor_mod._C_AVAILABLE = True
    _close(_flat(Tensor(fwd_c)), _flat(Tensor(fwd_py)))
    _close(_flat(Tensor(grad_c)), _flat(Tensor(grad_py)))
    # 1-d forward uses the kernel too (rows=1).
    calls.clear()
    tensor_mod._layer_norm_fwd_c = spy
    try:
        Tensor([1.0, 2.0, 3.0], requires_grad=True).layer_norm()
        assert calls == [(1, 3)], f"1-d kernel calls: {calls}"
    finally:
        tensor_mod._layer_norm_fwd_c = orig
    # Gradcheck on the C-forward path (gradcheck only supports
    # 1-d inputs, reshaped inside the checked function).
    assert gradcheck(
        lambda v: (v.reshape((1, 3)).layer_norm() *
                   Tensor([[1.0, 0.0, 0.0]])).sum(),
        Tensor([1.0, 2.0, 3.0], requires_grad=True))
    print("test_layer_norm_forward_uses_c_kernel OK")


def _softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    z = sum(exps)
    return [e / z for e in exps]


def _softmax_grad_py(g, s, rows, cols, dim):
    out = [0.0] * (rows * cols)
    if dim == 1:
        for r in range(rows):
            dot = sum(g[r * cols + c] * s[r * cols + c]
                      for c in range(cols))
            for c in range(cols):
                out[r * cols + c] = s[r * cols + c] * (g[r * cols + c] - dot)
    else:
        for c in range(cols):
            dot = sum(g[r * cols + c] * s[r * cols + c]
                      for r in range(rows))
            for r in range(rows):
                out[r * cols + c] = s[r * cols + c] * (g[r * cols + c] - dot)
    return out


# -- C softmax grads (slice 2) ----------------------------------------------

def test_c_softmax_grads_matches():
    # Hand cases (row-wise and column-wise), then random vs the
    # Python formula: grad_i = s_i * (g_i - sum_j g_j * s_j) per slice.
    g = [1.0, 0.0, 0.0]
    s = _softmax([1.0, 2.0, 3.0])
    got = dc.softmax_grads_c(array("f", g), array("f", s), 1, 3, 1)
    dot = s[0]
    _close(list(got), [s[0] * (1.0 - dot), s[1] * (0.0 - dot),
                       s[2] * (0.0 - dot)])
    # Column-wise (2, 2): the slices are the columns.
    g2 = [1.0, 1.0, 0.0, 0.0]
    s2 = [0.5, 0.5, 0.5, 0.5]
    got2 = dc.softmax_grads_c(array("f", g2), array("f", s2), 2, 2, 0)
    _close(list(got2), [0.25, 0.25, -0.25, -0.25])
    # Random shapes vs the Python formula, both dims.
    rng = random.Random(25)
    for rows, cols in ((8, 16), (8, 64), (3, 5), (1, 7)):
        g = [rng.uniform(-2, 2) for _ in range(rows * cols)]
        xs = [rng.uniform(-2, 2) for _ in range(rows * cols)]
        s = []
        for r in range(rows):
            s += _softmax(xs[r * cols:(r + 1) * cols])
        for dim in (1, 0):
            got = dc.softmax_grads_c(array("f", g), array("f", s),
                                     rows, cols, dim)
            _close(list(got),
                   _softmax_grad_py(g, s, rows, cols, dim), tol=1e-4)
    print("test_c_softmax_grads_matches OK")


def test_softmax_backward_uses_c_kernel():
    # The softmax backward calls softmax_grads_c once per call
    # when the C core is built; the stored grad is a _from_raw
    # Tensor (its _backward is the shared no-op). Grads agree
    # with the Python path on both dims.
    calls = []
    orig = tensor_mod._softmax_grads_c

    def spy(g, s, rows, cols, dim):
        calls.append((rows, cols, dim))
        return orig(g, s, rows, cols, dim)

    tensor_mod._softmax_grads_c = spy
    try:
        a = Tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], requires_grad=True)
        w = Tensor([[0.5, -1.0, 2.0], [1.0, 1.0, 1.0]])
        (a.softmax() * w).sum().backward()
        assert calls == [(2, 3, 1)], f"kernel calls: {calls}"
        assert a.grad._backward is tensor_mod._noop_backward
        grad_c = _flat(a.grad)
        # Column-wise: dim=0.
        calls.clear()
        b = Tensor([[1.0, 2.0], [0.5, -1.0]], requires_grad=True)
        (b.softmax(dim=0) * Tensor([[1.0, 1.0], [0.0, 0.0]])).sum().backward()
        assert calls == [(2, 2, 0)], f"dim=0 kernel calls: {calls}"
        grad0_c = _flat(b.grad)
        # 1-d: rows=1, cols=numel, dim=1.
        calls.clear()
        c = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        (c.softmax() * Tensor([1.0, 0.0, 0.0])).sum().backward()
        assert calls == [(1, 3, 1)], f"1-d kernel calls: {calls}"
    finally:
        tensor_mod._softmax_grads_c = orig

    tensor_mod._C_AVAILABLE = False
    try:
        a2 = Tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], requires_grad=True)
        (a2.softmax() * w).sum().backward()
        grad_py = _flat(a2.grad)
        b2 = Tensor([[1.0, 2.0], [0.5, -1.0]], requires_grad=True)
        (b2.softmax(dim=0) * Tensor([[1.0, 1.0], [0.0, 0.0]])).sum().backward()
        grad0_py = _flat(b2.grad)
    finally:
        tensor_mod._C_AVAILABLE = True
    _close(grad_c, grad_py)
    _close(grad0_c, grad0_py)
    # Gradcheck on the C-grad path (gradcheck only supports 1-d
    # inputs, reshaped inside the checked function).
    assert gradcheck(
        lambda v: (v.reshape((1, 3)).softmax() *
                   Tensor([[1.0, 0.0, 0.0]])).sum(),
        Tensor([1.0, 2.0, 3.0], requires_grad=True))
    print("test_softmax_backward_uses_c_kernel OK")


def _narrow_scatter_py(g, rows, cols, dim, start, length):
    out = [0.0] * (rows * cols)
    if dim == 0:
        for r in range(length):
            for c in range(cols):
                out[(start + r) * cols + c] = g[r * cols + c]
    else:
        for r in range(rows):
            for c in range(length):
                out[r * cols + start + c] = g[r * length + c]
    return out


# -- C narrow scatter (slice 3) ----------------------------------------------

def test_c_narrow_grad_matches():
    # Hand cases (1-d, 2-d row block, 2-d column block), then
    # random vs the Python scatter: a zeroed buffer with the grad
    # in the sliced block, zeros elsewhere.
    got = dc.narrow_grad_c(array("f", [2.0, 3.0, 4.0]), 1, 5, 1, 1, 3)
    _close(list(got), [0.0, 2.0, 3.0, 4.0, 0.0])
    got = dc.narrow_grad_c(array("f", [1.0, 2.0, 3.0, 4.0]), 3, 2, 0, 1, 2)
    _close(list(got), [0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    got = dc.narrow_grad_c(array("f", [2.0, 3.0, 4.0, 5.0]), 2, 4, 1, 1, 2)
    _close(list(got), [0.0, 2.0, 3.0, 0.0, 0.0, 4.0, 5.0, 0.0])
    # Zero-length block: all zeros.
    got = dc.narrow_grad_c(array("f", []), 2, 3, 0, 1, 0)
    _close(list(got), [0.0] * 6)
    rng = random.Random(25)
    for rows, cols, dim in ((8, 16, 0), (8, 16, 1), (8, 64, 1),
                            (3, 5, 0), (1, 7, 1)):
        start = rng.randrange(0, rows if dim == 0 else cols)
        max_len = (rows if dim == 0 else cols) - start
        length = rng.randrange(0, max_len + 1)
        n = length * cols if dim == 0 else rows * length
        g = [rng.uniform(-2, 2) for _ in range(n)]
        got = dc.narrow_grad_c(array("f", g), rows, cols, dim,
                               start, length)
        _close(list(got),
               _narrow_scatter_py(g, rows, cols, dim, start, length))
    print("test_c_narrow_grad_matches OK")


def test_narrow_backward_uses_c_kernel():
    # The narrow backward calls narrow_scatter_into_c once per
    # call when the C core is built (Day 28: the scatter writes
    # into the caller's zeroed array instead of narrow_grad_c
    # allocating a bytes object + frombytes); the stored grad is
    # a _from_raw Tensor. Grads agree with the Python path on
    # all three cases, and the 1-d-reshaped case gradchecks.
    calls = []
    orig = tensor_mod._narrow_scatter_into_c

    def spy(dst, g, rows, cols, dim, start, length):
        calls.append((rows, cols, dim, start, length))
        return orig(dst, g, rows, cols, dim, start, length)

    tensor_mod._narrow_scatter_into_c = spy
    try:
        a = Tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
                   requires_grad=True)
        (a.narrow(1, 1, 2) * Tensor([[2.0, 3.0], [4.0, 5.0]])).sum().backward()
        assert calls == [(2, 4, 1, 1, 2)], f"kernel calls: {calls}"
        assert a.grad._backward is tensor_mod._noop_backward
        grad_c = _flat(a.grad)
        calls.clear()
        b = Tensor([1.0, 2.0, 3.0, 4.0, 5.0], requires_grad=True)
        (b.narrow(0, 1, 3) * 2.0).sum().backward()
        assert calls == [(1, 5, 1, 1, 3)], f"1-d kernel calls: {calls}"
        grad1_c = list(b.grad.tolist())
        calls.clear()
        c = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                   requires_grad=True)
        (c.narrow(0, 1, 2) * 3.0).sum().backward()
        assert calls == [(3, 2, 0, 1, 2)], f"dim=0 kernel calls: {calls}"
        grad2_c = _flat(c.grad)
    finally:
        tensor_mod._narrow_scatter_into_c = orig

    tensor_mod._C_AVAILABLE = False
    try:
        a2 = Tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
                    requires_grad=True)
        (a2.narrow(1, 1, 2) * Tensor([[2.0, 3.0], [4.0, 5.0]])).sum().backward()
        grad_py = _flat(a2.grad)
        b2 = Tensor([1.0, 2.0, 3.0, 4.0, 5.0], requires_grad=True)
        (b2.narrow(0, 1, 3) * 2.0).sum().backward()
        grad1_py = list(b2.grad.tolist())
        c2 = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                    requires_grad=True)
        (c2.narrow(0, 1, 2) * 3.0).sum().backward()
        grad2_py = _flat(c2.grad)
    finally:
        tensor_mod._C_AVAILABLE = True
    _close(grad_c, grad_py)
    _close(grad1_c, grad1_py)
    _close(grad2_c, grad2_py)
    assert gradcheck(
        lambda v: (v.reshape((2, 3)).narrow(1, 1, 2) * 2.0).sum(),
        Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], requires_grad=True))
    print("test_narrow_backward_uses_c_kernel OK")


def _tape_run1(fn, a_vals):
    tape = dc.Tape()
    a = tape.leaf(list(a_vals), shape=(len(a_vals),))
    loss = fn(a)
    loss.backward()
    return loss.item(), list(a.grad)


def _tape_gradcheck1(fn, a_vals, tol=1e-2):
    # Numeric vs analytic grads for a tape function of one leaf
    # (same pattern as Day 24's two-leaf helper).
    eps = 1e-3
    val, ga = _tape_run1(fn, a_vals)
    for i in range(len(a_vals)):
        up = list(a_vals)
        dn = list(a_vals)
        up[i] += eps
        dn[i] -= eps
        vp, _ = _tape_run1(fn, up)
        vm, _ = _tape_run1(fn, dn)
        num = (vp - vm) / (2 * eps)
        assert abs(ga[i] - num) < tol, (
            f"grad mismatch leaf[0][{i}]: analytic {ga[i]}, numeric {num}")


# -- C tape tanh / GELU forward (slice 4) ------------------------------------

def test_c_tanh_fwd_matches():
    # Hand values, then random vs math.tanh.
    xs = [0.0, 1.0, -1.0, 2.0, -2.0, 0.5]
    got = dc.tanh_fwd_c(array("f", xs), len(xs))
    _close(list(got), [math.tanh(x) for x in xs])
    rng = random.Random(25)
    xs = [rng.uniform(-3, 3) for _ in range(64)]
    got = dc.tanh_fwd_c(array("f", xs), len(xs))
    _close(list(got), [math.tanh(x) for x in xs], tol=1e-6)
    print("test_c_tanh_fwd_matches OK")


def test_tape_tanh_forward_uses_c():
    # The tape tanh forward calls tanh_fwd_c once per call when
    # the C core is built. Values and grads agree with the Python
    # path (the backward reads the live output, unchanged).
    calls = []
    orig = dc.tanh_fwd_c

    def spy(x, n):
        calls.append(n)
        return orig(x, n)

    dc.tanh_fwd_c = spy
    try:
        val_c, grad_c = _tape_run1(lambda a: (a.tanh() * 2.0).sum(),
                                   [0.5, -1.0, 2.0, 0.25])
        assert calls == [4], f"kernel calls: {calls}"
    finally:
        dc.tanh_fwd_c = orig
    dc.C_AVAILABLE = False
    try:
        val_py, grad_py = _tape_run1(lambda a: (a.tanh() * 2.0).sum(),
                                     [0.5, -1.0, 2.0, 0.25])
    finally:
        dc.C_AVAILABLE = True
    assert abs(val_c - val_py) <= 1e-6, f"{val_c} vs {val_py}"
    _close(grad_c, grad_py)
    _tape_gradcheck1(lambda a: (a.tanh() * 2.0).sum(),
                     [0.5, -1.0, 2.0, 0.25])
    print("test_tape_tanh_forward_uses_c OK")


def test_tape_gelu_forward_uses_c():
    # The tape GELU forward calls gelu_fwd_c once per call when
    # the C core is built (the same kernel Tensor.gelu uses).
    # Values and grads agree with the Python path (the backward
    # already uses gelu_grads_c since Day 22, unchanged).
    calls = []
    orig = dc.gelu_fwd_c

    def spy(x, n):
        calls.append(n)
        return orig(x, n)

    dc.gelu_fwd_c = spy
    try:
        val_c, grad_c = _tape_run1(lambda a: a.gelu().sum(),
                                   [0.5, -1.0, 2.0, 0.25])
        assert calls == [4], f"kernel calls: {calls}"
    finally:
        dc.gelu_fwd_c = orig
    dc.C_AVAILABLE = False
    try:
        val_py, grad_py = _tape_run1(lambda a: a.gelu().sum(),
                                     [0.5, -1.0, 2.0, 0.25])
    finally:
        dc.C_AVAILABLE = True
    assert abs(val_c - val_py) <= 1e-6, f"{val_c} vs {val_py}"
    _close(grad_c, grad_py)
    _tape_gradcheck1(lambda a: a.gelu().sum(), [0.5, -1.0, 2.0, 0.25])
    print("test_tape_gelu_forward_uses_c OK")


def test_mul_grads_broadcast_bit_identical():
    """(Day 25 fix) ``mul_grads_broadcast_c`` is bit-identical to
    the Python path, not just close: the Python path rounds each
    product to float32 when it stores the product list, and only
    then sums in double — the first draft of the kernel summed the
    double products and stored once, which differs by ~1 ulp on
    the LayerNorm gamma grads and flips the tiny-LM trajectory
    (the Day 25 probe: C-on 11 epochs / 0.4188, C-off exploding at
    epoch 15 / 7.4056 before the fix). Two pins: the kernel
    equals the Python-path computation exactly on random data,
    and a (m, n) * (n,) mul backward gives exactly equal grads
    with the C paths on and off.
    """
    from darklearn import darkcore as dc
    rnd = random.Random(25)
    rows, cols = 8, 16
    # operands are float32 in the real path (they come from
    # array('f') storage), so round them first — the expected
    # computation must start from the same values the kernel sees.
    g = [float(array("f", [rnd.uniform(-2.0, 2.0)])[0])
         for _ in range(rows * cols)]
    a = [float(array("f", [rnd.uniform(-1.0, 1.0)])[0])
         for _ in range(rows * cols)]
    b = [float(array("f", [rnd.uniform(-1.0, 1.0)])[0])
         for _ in range(cols)]
    ga_c, gb_c = dc.mul_grads_broadcast_c(
        array("f", g), array("f", a), array("f", b), rows, cols)
    # the Python path, exactly as Tensor.__mul__._bw does it:
    # products rounded to float32 first, then summed in double.
    gb_py = []
    for j in range(cols):
        acc = 0.0
        for r in range(rows):
            acc += float(array("f", [g[r * cols + j] * a[r * cols + j]])[0])
        gb_py.append(acc)
    assert list(gb_c) == [float(array("f", [v])[0]) for v in gb_py], \
        "grad_b differs from the Python path"
    ga_py = [g[i] * b[i % cols] for i in range(rows * cols)]
    assert list(ga_c) == [float(array("f", [v])[0]) for v in ga_py], \
        "grad_a differs from the Python path"
    # toggle parity, exact equality (not a tolerance)
    x = Tensor([rnd.uniform(-1.0, 1.0) for _ in range(rows * cols)],
               shape=(rows, cols), requires_grad=True)
    w = Tensor([rnd.uniform(-1.0, 1.0) for _ in range(cols)],
               shape=(cols,), requires_grad=True)
    y = (x * w).sum()
    y.backward()
    gx_c, gw_c = list(x.grad._data), list(w.grad._data)
    x.zero_grad(); w.zero_grad()
    tensor_mod._C_AVAILABLE = False
    try:
        y = (x * w).sum()
        y.backward()
    finally:
        tensor_mod._C_AVAILABLE = True
    assert list(x.grad._data) == gx_c, "x grad differs across the toggle"
    assert list(w.grad._data) == gw_c, "w grad differs across the toggle"
    print("test_mul_grads_broadcast_bit_identical OK")


def test_layer_norm_c_python_bit_identical():
    """(Day 25 fix) ``layer_norm`` is bit-identical across the
    toggle: the C kernel stores the saved x_hat / inv_std as
    float32, so the Python path rounds its saved values to
    float32 too (before the fix it kept them as doubles, and the
    ~1e-7 difference flipped the tiny-LM trajectory). Exact
    equality of the forward output and both grads, C on vs off.
    """
    rnd = random.Random(26)
    vals = [rnd.uniform(-2.0, 2.0) for _ in range(8 * 16)]
    x = Tensor(vals, shape=(8, 16), requires_grad=True)
    y = x.layer_norm().sum()
    y.backward()
    out_c, gx_c = list(y._data), list(x.grad._data)
    x.zero_grad()
    tensor_mod._C_AVAILABLE = False
    try:
        y = x.layer_norm().sum()
        y.backward()
    finally:
        tensor_mod._C_AVAILABLE = True
    assert list(y._data) == out_c, "layer_norm out differs across toggle"
    assert list(x.grad._data) == gx_c, "layer_norm grad differs across toggle"
    print("test_layer_norm_c_python_bit_identical OK")


def test_softmax_grads_bit_identical():
    """(Day 25 fix) ``softmax_grads`` is bit-identical to the
    Python path, not just close. The first draft differed by 1
    ulp on peaked rows: the Python path used ``sum()``, which is
    Neumaier-compensated on CPython 3.12, while the kernel adds
    naively — and the cancellation in ``s*(g-dot)`` (g and dot
    agree to ~11 digits) amplifies that 1 ulp into a ~6e-6
    relative grad difference. The Python path now uses a plain
    loop too. These are the real step-36 tiny-LM rows that exposed
    it (a 1.0 next to ~1e-11 values, grads that nearly cancel the
    dot); the kernel must equal the Python loop exactly on them.
    """
    from darklearn import darkcore as dc
    rows = [
        ([3.6170805933766204e-11, 1.0, 2.4149061527452812e-17, 0.0,
          0.0, 0.0, 0.0, 0.0],
         [-0.015033742412924767, -0.01583155058324337,
          0.022947140038013458, -0.0037757919635623693,
          -0.00029402662767097354, -0.00715752225369215,
          0.005094817839562893, 0.006655888166278601]),
        ([1.0, 2.0850232651525857e-10, 4.809086462387313e-11,
          5.4960685308413915e-11, 2.4444075236162988e-11,
          5.305354419671282e-11, 1.498475371564112e-10, 5.691906945770597e-09],
         [1.3098162412643433, -1.1739567518234253, -1.1670022010803223,
          -1.2139514684677124, -1.2640944719314575, -1.4091405868530273,
          -1.2496472597122192, -1.1141752004623413]),
        ([1.2916027358755855e-08, 4.46269540418931e-12, 1.0,
          3.5063525000156304e-11, 1.964462392669425e-13,
          3.9558291521347945e-16, 2.4188152362666394e-15,
          2.8045853806652962e-15],
         [6.752872195647797e-06, -0.0009330505854450166,
          -0.0007222613785415888, -0.0009382985299453139,
          -9.497329301666468e-05, 0.0004481301293708384,
          -0.00025553832529112697, -0.0006325729191303253]),
    ]
    for s_row, g_row in rows:
        s = array("f", s_row)
        g = array("f", g_row)
        got = dc.softmax_grads_c(g, s, 1, 8, 1)
        # the Python path, exactly as Tensor.softmax._bw does it
        # now (plain loop, not sum())
        dot = 0.0
        for gi, si in zip(g_row, s_row):
            dot += float(gi) * float(si)
        want = [float(array("f", [si * (gi - dot)])[0])
                for gi, si in zip(g_row, s_row)]
        assert list(got) == want, f"kernel {list(got)} vs python {want}"
    # Tensor-level toggle parity, exact equality, random data
    rnd = random.Random(27)
    x = Tensor([rnd.uniform(-2.0, 2.0) for _ in range(8 * 8)],
               shape=(8, 8), requires_grad=True)
    y = x.softmax().sum()
    y.backward()
    gx_c = list(x.grad._data)
    x.zero_grad()
    tensor_mod._C_AVAILABLE = False
    try:
        y = x.softmax().sum()
        y.backward()
    finally:
        tensor_mod._C_AVAILABLE = True
    assert list(x.grad._data) == gx_c, "softmax grad differs across toggle"
    print("test_softmax_grads_bit_identical OK")


def test_layer_norm_bit_identical_adversarial():
    """(Day 25 fix) ``layer_norm`` stays bit-identical across the
    toggle on values where ``sum()`` and a naive loop disagree:
    [1.0, 1e-16, ...] — CPython 3.12's compensated sum() keeps the
    tiny terms (mean 0.12500000000000008) while a naive loop drops
    them (mean 0.125) — and the C kernel is naive, so the Python
    path must be too. Exact equality of forward and backward.
    """
    vals = [1.0] + [1e-16] * 7
    x = Tensor(vals, shape=(8,), requires_grad=True)
    y = x.layer_norm().sum()
    y.backward()
    out_c, gx_c = list(y._data), list(x.grad._data)
    x.zero_grad()
    tensor_mod._C_AVAILABLE = False
    try:
        y = x.layer_norm().sum()
        y.backward()
    finally:
        tensor_mod._C_AVAILABLE = True
    assert list(y._data) == out_c, "layer_norm out differs across toggle"
    assert list(x.grad._data) == gx_c, "layer_norm grad differs across toggle"
    print("test_layer_norm_bit_identical_adversarial OK")


if __name__ == "__main__":
    test_c_layer_norm_fwd_matches()
    test_layer_norm_forward_uses_c_kernel()
    test_c_softmax_grads_matches()
    test_softmax_backward_uses_c_kernel()
    test_c_narrow_grad_matches()
    test_narrow_backward_uses_c_kernel()
    test_c_tanh_fwd_matches()
    test_tape_tanh_forward_uses_c()
    test_tape_gelu_forward_uses_c()
    test_mul_grads_broadcast_bit_identical()
    test_layer_norm_c_python_bit_identical()
    test_softmax_grads_bit_identical()
    test_layer_norm_bit_identical_adversarial()
    print("day25 tests OK")
