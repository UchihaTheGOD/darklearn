"""Day 26 tests (Month 6 — C layer_norm grads, matmul_t grads
fused accumulation, C softmax forward, C tape tanh grads).

    python3 tests/test_day26.py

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


def _layer_norm_grad_py(g, xh, inv, rows, cols):
    """Reference LayerNorm grad, plain loops in slice order —
    the same arithmetic ``Tensor.layer_norm._bw``'s Python path
    uses (and the C kernel must match bit-for-bit)."""
    out = []
    for r in range(rows):
        mean_dy = 0.0
        mean_dy_xh = 0.0
        for c in range(cols):
            mean_dy += g[r * cols + c]
            mean_dy_xh += g[r * cols + c] * xh[r * cols + c]
        mean_dy /= cols
        mean_dy_xh /= cols
        iv = inv[r]
        for c in range(cols):
            out.append(iv * (g[r * cols + c] - mean_dy
                             - xh[r * cols + c] * mean_dy_xh))
    return array("f", out)


# -- C layer_norm grads (slice 1) ------------------------------------------

def test_c_layer_norm_grads_matches():
    # Hand case, then random shapes vs the plain-loop reference.
    # The reference must use the float32-rounded inputs (the
    # kernel reads float32 buffers): unrounded doubles differ by
    # ~1 ulp (Day 25's test bug 7, same class).
    g = [0.5, -1.0, 2.0, 0.25, 1.5, -0.5]
    xh = [0.1, -0.2, 0.3, 0.4, -0.5, 0.6]
    inv = [0.9, 1.1]
    got = dc.layer_norm_grads_c(array("f", g), array("f", xh),
                                array("f", inv), 2, 3)
    want = _layer_norm_grad_py(list(array("f", g)), list(array("f", xh)),
                               list(array("f", inv)), 2, 3)
    assert list(got) == list(want), f"{list(got)} vs {list(want)}"
    rng = random.Random(26)
    for rows, cols in ((8, 16), (8, 64), (1, 7), (5, 1), (8, 384)):
        g = [rng.uniform(-2, 2) for _ in range(rows * cols)]
        xh = [rng.uniform(-2, 2) for _ in range(rows * cols)]
        inv = [rng.uniform(0.5, 2.0) for _ in range(rows)]
        got = dc.layer_norm_grads_c(array("f", g), array("f", xh),
                                    array("f", inv), rows, cols)
        want = _layer_norm_grad_py(list(array("f", g)),
                                   list(array("f", xh)),
                                   list(array("f", inv)), rows, cols)
        assert list(got) == list(want), \
            f"rows={rows} cols={cols}: {list(got)[:4]} vs {list(want)[:4]}"
    print("test_c_layer_norm_grads_matches OK")


def test_layer_norm_backward_uses_c_kernel():
    # The layer_norm backward calls layer_norm_grads_c once per
    # call when the C core is built; the Python path is used when
    # it is not. Grads agree between the two paths.
    calls = []
    orig = tensor_mod._layer_norm_grads_c

    def spy(g, xh, inv, rows, cols):
        calls.append((rows, cols))
        return orig(g, xh, inv, rows, cols)

    tensor_mod._layer_norm_grads_c = spy
    try:
        a = Tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]], requires_grad=True)
        out = a.layer_norm()
        (out * Tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])).sum().backward()
        assert calls == [(2, 3)], f"kernel calls: {calls}"
        grad_c = a.grad.tolist()
    finally:
        tensor_mod._layer_norm_grads_c = orig

    tensor_mod._C_AVAILABLE = False
    try:
        b = Tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]], requires_grad=True)
        out2 = b.layer_norm()
        (out2 * Tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])).sum().backward()
        grad_py = b.grad.tolist()
    finally:
        tensor_mod._C_AVAILABLE = True
    _close(_flat(Tensor(grad_c)), _flat(Tensor(grad_py)))
    # 1-d backward uses the kernel too (rows=1).
    calls.clear()
    tensor_mod._layer_norm_grads_c = spy
    try:
        a = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        a.layer_norm().sum().backward()
        assert calls == [(1, 3)], f"1-d kernel calls: {calls}"
    finally:
        tensor_mod._layer_norm_grads_c = orig
    print("test_layer_norm_backward_uses_c_kernel OK")


def test_layer_norm_grads_bit_identical():
    # C-on vs C-off grads are exactly equal on random shapes —
    # the kernel accumulates in double in the same order as the
    # Python path's plain loops (Day 25 lesson: the Python path
    # must not use sum()). Unlike softmax, no adversarial row is
    # hardcoded here: a 200k-row search found no input where the
    # compensated sum() and the naive loop differ in the final
    # float32 grad — the LayerNorm formula has no cancellation
    # that amplifies a 1-ulp mean difference the way s*(g-dot)
    # does — so the pin is the exact toggle agreement, not a
    # single row.
    rng = random.Random(26)
    for rows, cols in ((8, 16), (8, 64), (3, 5)):
        x = [rng.uniform(-3, 3) for _ in range(rows * cols)]
        g = [rng.uniform(-2, 2) for _ in range(rows * cols)]
        a = Tensor(x, shape=(rows, cols), requires_grad=True)
        (a.layer_norm() * Tensor(g, shape=(rows, cols))).sum().backward()
        grad_c = list(a.grad._data)
        tensor_mod._C_AVAILABLE = False
        try:
            b = Tensor(x, shape=(rows, cols), requires_grad=True)
            (b.layer_norm() * Tensor(g, shape=(rows, cols))).sum().backward()
            grad_py = list(b.grad._data)
        finally:
            tensor_mod._C_AVAILABLE = True
        assert grad_c == grad_py, \
            f"rows={rows} cols={cols}: C and Python grads differ"
    print("test_layer_norm_grads_bit_identical OK")


def test_layer_norm_gradcheck():
    def f(x):
        return x.layer_norm().sum()
    assert gradcheck(f, Tensor([0.5, -1.0, 2.0, 0.25],
                               requires_grad=True))
    # 2-d via a (1, n) reshape (gradcheck only supports 1-d inputs).
    def f2(x):
        return x.reshape(1, 4).layer_norm().sum()
    assert gradcheck(f2, Tensor([0.5, -1.0, 2.0, 0.25],
                                requires_grad=True))
    print("test_layer_norm_gradcheck OK")


# -- C softmax forward (slice 3) -------------------------------------------

def _softmax_py(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    total = 0.0
    for e in exps:
        total += e
    return [e / total for e in exps]


def test_c_softmax_fwd_matches():
    # Hand cases, then random shapes vs the plain-loop reference
    # (float32-rounded inputs, as in the layer_norm grad test).
    x = [1.0, 2.0, 3.0, 0.5, -1.0, 2.0]
    got = dc.softmax_fwd_c(array("f", x), 2, 3, 1)
    want = _softmax_py(list(array("f", x[:3]))) \
        + _softmax_py(list(array("f", x[3:])))
    assert list(array("f", want)) == list(got), \
        f"{list(got)} vs {want}"
    # Column-wise (dim 0): each column is a slice.
    got0 = dc.softmax_fwd_c(array("f", x), 2, 3, 0)
    cols = [[x[r * 3 + c] for r in range(2)] for c in range(3)]
    want0 = [0.0] * 6
    for c in range(3):
        w = _softmax_py(list(array("f", cols[c])))
        for r in range(2):
            want0[r * 3 + c] = w[r]
    assert list(array("f", want0)) == list(got0), \
        f"{list(got0)} vs {want0}"
    # 1-d is rows=1.
    got1 = dc.softmax_fwd_c(array("f", [100.0, 0.0, -100.0]), 1, 3, 1)
    want1 = _softmax_py(list(array("f", [100.0, 0.0, -100.0])))
    assert list(array("f", want1)) == list(got1)
    # Random shapes, both dims.
    rng = random.Random(26)
    for rows, cols in ((8, 16), (8, 64), (1, 7), (5, 1)):
        x = [rng.uniform(-3, 3) for _ in range(rows * cols)]
        for dim in (0, 1):
            got = dc.softmax_fwd_c(array("f", x), rows, cols, dim)
            want = [0.0] * (rows * cols)
            if dim == 1:
                for r in range(rows):
                    w = _softmax_py(list(array("f", x[r * cols:(r + 1) * cols])))
                    want[r * cols:(r + 1) * cols] = w
            else:
                for c in range(cols):
                    w = _softmax_py(list(array("f", [x[r * cols + c]
                                                    for r in range(rows)])))
                    for r in range(rows):
                        want[r * cols + c] = w[r]
            assert list(array("f", want)) == list(got), \
                f"rows={rows} cols={cols} dim={dim}"
    print("test_c_softmax_fwd_matches OK")


def test_softmax_forward_uses_c_kernel():
    # The softmax forward calls softmax_fwd_c once per call when
    # the C core is built; the Python path is used when it is not.
    # Forward values and grads agree between the two paths.
    calls = []
    orig = tensor_mod._softmax_fwd_c

    def spy(x, rows, cols, dim):
        calls.append((rows, cols, dim))
        return orig(x, rows, cols, dim)

    tensor_mod._softmax_fwd_c = spy
    try:
        a = Tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]], requires_grad=True)
        out = a.softmax()
        (out * Tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])).sum().backward()
        assert calls == [(2, 3, 1)], f"kernel calls: {calls}"
        fwd_c, grad_c = out.tolist(), a.grad.tolist()
    finally:
        tensor_mod._softmax_fwd_c = orig

    tensor_mod._C_AVAILABLE = False
    try:
        b = Tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]], requires_grad=True)
        out2 = b.softmax()
        (out2 * Tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])).sum().backward()
        fwd_py, grad_py = out2.tolist(), b.grad.tolist()
    finally:
        tensor_mod._C_AVAILABLE = True
    _close(_flat(Tensor(fwd_c)), _flat(Tensor(fwd_py)))
    _close(_flat(Tensor(grad_c)), _flat(Tensor(grad_py)))
    # dim 0 and 1-d forward use the kernel too.
    calls.clear()
    tensor_mod._softmax_fwd_c = spy
    try:
        Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True).softmax(dim=0)
        assert calls == [(2, 2, 0)], f"dim 0 kernel calls: {calls}"
        Tensor([1.0, 2.0, 3.0], requires_grad=True).softmax()
        assert calls == [(2, 2, 0), (1, 3, 1)], \
            f"1-d kernel calls: {calls}"
    finally:
        tensor_mod._softmax_fwd_c = orig
    print("test_softmax_forward_uses_c_kernel OK")


def test_softmax_fwd_bit_identical():
    # C-on vs C-off forwards are exactly equal on random shapes
    # and on a peaked row (the Day 25 case: one entry ~1, the
    # rest ~0, where the compensated sum() and the naive loop
    # differ by 1 ulp and the division amplifies it).
    rng = random.Random(26)
    for rows, cols in ((8, 16), (8, 64), (3, 5)):
        x = [rng.uniform(-3, 3) for _ in range(rows * cols)]
        for dim in (0, 1):
            a = Tensor(x, shape=(rows, cols), requires_grad=True)
            fwd_c = a.softmax(dim=dim).tolist()
            tensor_mod._C_AVAILABLE = False
            try:
                b = Tensor(x, shape=(rows, cols), requires_grad=True)
                fwd_py = b.softmax(dim=dim).tolist()
            finally:
                tensor_mod._C_AVAILABLE = True
            assert fwd_c == fwd_py, \
                f"rows={rows} cols={cols} dim={dim}: C and Python differ"
    # Peaked row, both dims.
    x = [100.0, 0.0, -100.0, 50.0, -50.0, 0.5, -0.5, 2.0,
         0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for dim in (0, 1):
        a = Tensor(x, shape=(2, 8), requires_grad=True)
        fwd_c = a.softmax(dim=dim).tolist()
        tensor_mod._C_AVAILABLE = False
        try:
            b = Tensor(x, shape=(2, 8), requires_grad=True)
            fwd_py = b.softmax(dim=dim).tolist()
        finally:
            tensor_mod._C_AVAILABLE = True
        assert fwd_c == fwd_py, f"peaked dim={dim}: C and Python differ"
    print("test_softmax_fwd_bit_identical OK")


def test_softmax_fwd_gradcheck():
    # Gradcheck with the C forward on (the backward was already
    # C since Day 25): forward + backward agree with finite
    # differences.
    def f(x):
        return x.softmax().sum()
    assert gradcheck(f, Tensor([0.5, -1.0, 2.0, 0.25],
                               requires_grad=True))
    def f2(x):
        return x.reshape(1, 4).softmax(dim=0).sum()
    assert gradcheck(f2, Tensor([0.5, -1.0, 2.0, 0.25],
                                requires_grad=True))
    print("test_softmax_fwd_gradcheck OK")


# -- C tape tanh grads (slice 4) -------------------------------------------

def test_c_tanh_grads_matches():
    # Hand cases, then random vs the Python loop (float32-rounded
    # inputs, as in the other kernel tests).
    g = [1.0, 2.0, -1.0, 0.5]
    out = [0.5, -0.5, 0.0, 0.9]
    got = dc.tanh_grads_c(array("f", g), array("f", out), 4)
    want = array("f", [gv * (1.0 - ov * ov)
                       for gv, ov in zip(list(array("f", g)),
                                         list(array("f", out)))])
    assert list(got) == list(want), f"{list(got)} vs {list(want)}"
    rng = random.Random(26)
    for n in (8, 64, 512):
        g = [rng.uniform(-2, 2) for _ in range(n)]
        out = [rng.uniform(-1, 1) for _ in range(n)]
        got = dc.tanh_grads_c(array("f", g), array("f", out), n)
        want = array("f", [gv * (1.0 - ov * ov)
                           for gv, ov in zip(list(array("f", g)),
                                             list(array("f", out)))])
        assert list(got) == list(want), f"n={n}"
    print("test_c_tanh_grads_matches OK")


def test_tape_tanh_backward_uses_c_kernel():
    # The tape's tanh backward calls tanh_grads_c once per record
    # when the C core is built; the Python loop is used when it
    # is not. Grads agree between the two paths.
    calls = []
    orig = dc.tanh_grads_c

    def spy(g, out, n):
        calls.append(n)
        return orig(g, out, n)

    dc.tanh_grads_c = spy
    try:
        tape = dc.Tape()
        a = tape.leaf([0.5, -1.0, 2.0, 0.25], shape=(2, 2))
        a.tanh().sum().backward()
        assert calls == [4], f"kernel calls: {calls}"
        grad_c = list(tape.grads[a._idx])
    finally:
        dc.tanh_grads_c = orig

    dc.C_AVAILABLE = False
    try:
        tape2 = dc.Tape()
        b = tape2.leaf([0.5, -1.0, 2.0, 0.25], shape=(2, 2))
        b.tanh().sum().backward()
        grad_py = list(tape2.grads[b._idx])
    finally:
        dc.C_AVAILABLE = True
    assert grad_c == grad_py, f"{grad_c} vs {grad_py}"
    print("test_tape_tanh_backward_uses_c_kernel OK")


def test_tape_tanh_grads_bit_identical():
    # C-on vs C-off tape tanh grads are exactly equal (the
    # formula is one product per element, no accumulation order
    # to get wrong — the pin is that the two paths agree).
    rng = random.Random(26)
    for n in (8, 64):
        vals = [rng.uniform(-2, 2) for _ in range(n)]
        tape = dc.Tape()
        a = tape.leaf(vals, shape=(n,))
        a.tanh().sum().backward()
        grad_c = list(tape.grads[a._idx])
        dc.C_AVAILABLE = False
        try:
            tape2 = dc.Tape()
            b = tape2.leaf(vals, shape=(n,))
            b.tanh().sum().backward()
            grad_py = list(tape2.grads[b._idx])
        finally:
            dc.C_AVAILABLE = True
        assert grad_c == grad_py, f"n={n}: {grad_c[:4]} vs {grad_py[:4]}"
    print("test_tape_tanh_grads_bit_identical OK")


def test_tape_tanh_gradcheck():
    # Direct numeric check on the tape tanh grad: the tape has no
    # gradcheck helper, so differentiate (tanh(x)).sum() by
    # central differences element by element.
    import random as _r
    rng = _r.Random(26)
    vals = [rng.uniform(-1.5, 1.5) for _ in range(4)]
    eps = 1e-4
    tape = dc.Tape()
    a = tape.leaf(vals, shape=(4,))
    a.tanh().sum().backward()
    analytic = list(tape.grads[a._idx])
    for i in range(4):
        plus = vals[:]; plus[i] += eps
        minus = vals[:]; minus[i] -= eps
        t1 = dc.Tape(); x1 = t1.leaf(plus, shape=(4,))
        f1 = x1.tanh().sum()._data[0]
        t2 = dc.Tape(); x2 = t2.leaf(minus, shape=(4,))
        f2 = x2.tanh().sum()._data[0]
        numeric = (f1 - f2) / (2 * eps)
        assert abs(analytic[i] - numeric) < 1e-3, \
            f"i={i}: analytic {analytic[i]} vs numeric {numeric}"
    print("test_tape_tanh_gradcheck OK")


# -- matmul_t grads, fused accumulation (slice 2) --------------------------

def test_matmul_t_grads_fused_bit_identical():
    # The Day 26 fused kernel (one i, j, k2 pass over double
    # buffers) vs the Python loops in matmul_t._bw: exact
    # equality — the per-element summation order is unchanged
    # (grad_a terms in j ascending, grad_b terms in i ascending),
    # so the double sums are identical term by term. The probe
    # that motivated the rewrite is ~/workspace/
    # day26_probe_matmul_t.py: the kernel was 81–100% of the
    # _bw call and the _from_raw/_accum wrapper only ~1 us, so
    # the wrapper was not the cost — the strided reads were.
    rng = random.Random(26)
    for (m, k, n) in [(8, 16, 16), (8, 16, 384), (8, 64, 16),
                      (3, 5, 7), (1, 4, 1)]:
        a = Tensor([rng.uniform(-2, 2) for _ in range(m * k)],
                   shape=(m, k), requires_grad=True)
        b = Tensor([rng.uniform(-2, 2) for _ in range(n * k)],
                   shape=(n, k), requires_grad=True)
        out = a.matmul_t(b)
        out.grad = Tensor([rng.uniform(-2, 2) for _ in range(m * n)],
                          shape=(m, n))
        out._backward()
        g_c = (list(a.grad._data), list(b.grad._data))
        tensor_mod._C_AVAILABLE = False
        try:
            a2 = Tensor(list(a._data), shape=(m, k), requires_grad=True)
            b2 = Tensor(list(b._data), shape=(n, k), requires_grad=True)
            out2 = a2.matmul_t(b2)
            out2.grad = Tensor(list(out.grad._data), shape=(m, n))
            out2._backward()
            g_py = (list(a2.grad._data), list(b2.grad._data))
        finally:
            tensor_mod._C_AVAILABLE = True
        assert g_c == g_py, f"({m},{k},{n}): C and Python grads differ"
    print("test_matmul_t_grads_fused_bit_identical OK")


def test_matmul_t_grads_fused_zero_size():
    # Empty shapes return empty grads (the fused kernel's
    # accumulator mallocs guard the zero-size case).
    ga, gb = dc.matmul_t_grads_c(array("f", []), array("f", []),
                                 array("f", []), 0, 4, 0)
    assert list(ga) == [] and list(gb) == []
    # k=0 with m, n > 0: the grad has m*n elements (all zero),
    # the operands are empty, and both grads come back empty.
    ga, gb = dc.matmul_t_grads_c(array("f", [0.0] * 6), array("f", []),
                                 array("f", []), 2, 0, 3)
    assert list(ga) == [] and list(gb) == []
    print("test_matmul_t_grads_fused_zero_size OK")


if __name__ == "__main__":
    test_c_layer_norm_grads_matches()
    test_layer_norm_backward_uses_c_kernel()
    test_layer_norm_grads_bit_identical()
    test_layer_norm_gradcheck()
    test_c_softmax_fwd_matches()
    test_softmax_forward_uses_c_kernel()
    test_softmax_fwd_bit_identical()
    test_softmax_fwd_gradcheck()
    test_c_tanh_grads_matches()
    test_tape_tanh_backward_uses_c_kernel()
    test_tape_tanh_grads_bit_identical()
    test_tape_tanh_gradcheck()
    test_matmul_t_grads_fused_bit_identical()
    test_matmul_t_grads_fused_zero_size()
    print("day26 tests OK")
