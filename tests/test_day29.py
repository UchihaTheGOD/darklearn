"""Day 29 tests (Month 6 — _new_raw for the remaining list-builders,
C zero-d broadcast add/sub, nn.py constants via _from_raw, topo build
skips non-requiring subtrees).

    python3 tests/test_day29.py

Runs with plain ``python3`` (no pytest needed), like the other
day files.
"""

import math
import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import darklearn.darkcore as dc
from darklearn import Tensor
from darklearn import tensor as tensor_mod
from darklearn.autograd import gradcheck
from darklearn.nn import CrossEntropyLoss, scaled_dot_product_attention, \
    sinusoidal_positional_encoding


def _close(a, b, tol=1e-5):
    assert len(a) == len(b), f"length {len(a)} vs {len(b)}"
    for x, y in zip(a, b):
        assert abs(x - y) <= tol, f"{x} vs {y} (tol {tol})"


def _flat(t):
    return list(t._data)


# -- _new_raw for the remaining list-builders (slice 2) ---------------------

def test_getitem_forward_uses_new_raw():
    # getitem's forward used to build a list and route it through
    # __init__ (804 constructions/epoch); it now passes a fresh
    # array to _new, which takes ownership via _new_raw (Day 28).
    calls = []
    real = Tensor._new_raw

    def spy(self, data, shape, parents, op, backward_fn):
        calls.append(op)
        return real(self, data, shape, parents, op, backward_fn)

    Tensor._new_raw = spy
    try:
        a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        _ = a[1]
        b = Tensor([7.0, 8.0, 9.0])
        _ = b[2]
    finally:
        Tensor._new_raw = real
    assert calls.count("getitem") == 2, f"getitem _new_raw calls: {calls}"
    print("test_getitem_forward_uses_new_raw OK")


def test_sum_reshape_gather_rows_use_new_raw():
    # sum / reshape / gather_rows forward: same treatment as
    # getitem (804 / 402 / 402 constructions/epoch).
    calls = []
    real = Tensor._new_raw

    def spy(self, data, shape, parents, op, backward_fn):
        calls.append(op)
        return real(self, data, shape, parents, op, backward_fn)

    Tensor._new_raw = spy
    try:
        a = Tensor([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
        _ = a.sum()
        _ = a.reshape(4)
        _ = a.gather_rows([1, 0])
    finally:
        Tensor._new_raw = real
    for op in ("sum", "reshape", "gather_rows"):
        assert calls.count(op) == 1, f"{op} _new_raw calls: {calls}"
    print("test_sum_reshape_gather_rows_use_new_raw OK")


def test_exp_log_neg_cat_backward_uses_from_raw():
    # exp / log / neg / cat backward used to build the grad with
    # Tensor(...) (402 constructions/epoch each); the grad array is
    # now built directly and wrapped with _from_raw. The spy is
    # installed only around backward(), so the forward's own
    # _from_raw calls (via _new_raw) are not counted.
    real = Tensor._from_raw
    calls = []

    def spy(data, shape):
        calls.append(1)
        return real(data, shape)

    for build in (
        lambda x: x.exp().sum(),
        lambda x: x.log().sum(),
        lambda x: (-x).sum(),
        lambda x: Tensor.cat([x, x]).sum(),
    ):
        x = Tensor([0.5, 1.5, 2.5, 3.5], shape=(2, 2), requires_grad=True)
        loss = build(x)
        calls.clear()
        Tensor._from_raw = spy
        try:
            loss.backward()
        finally:
            Tensor._from_raw = real
        assert len(calls) >= 1, \
            f"expected a _from_raw call in backward, got {len(calls)}"
    print("test_exp_log_neg_cat_backward_uses_from_raw OK")


def test_converted_ops_gradcheck():
    # The _new_raw conversions are construction-only: values and
    # grads must be unchanged (gradcheck on every converted op).
    v = Tensor([0.5, 1.5, 2.5, 3.5], requires_grad=True)
    assert gradcheck(lambda t: t[1].sum() + t[2].sum(),
                     Tensor([0.5, 1.5, 2.5, 3.5], requires_grad=True))
    assert gradcheck(lambda t: t.sum(), v)
    assert gradcheck(lambda t: t.reshape(2, 2).sum(), v)
    assert gradcheck(lambda t: t.exp().sum(), v)
    assert gradcheck(lambda t: t.log().sum(), v)
    assert gradcheck(lambda t: (-t).sum(), v)
    assert gradcheck(lambda t: Tensor.cat([t, t]).sum(), v)
    # gather_rows with a repeated row: grad scatter-adds.
    a = Tensor([1.0, 2.0, 3.0, 4.0], shape=(2, 2), requires_grad=True)
    a.gather_rows([0, 1, 0]).sum().backward()
    _close(_flat(a.grad), [2.0, 2.0, 1.0, 1.0])
    print("test_converted_ops_gradcheck OK")


# -- C zero-d broadcast add/sub (slice 3) -----------------------------------

def test_zero_d_sub_uses_c_kernel():
    # row - Tensor([m]) (CrossEntropyLoss) and () + row take the C
    # kernel with cols=1; () - row keeps the Python path (sub does
    # not commute, the kernel's operand order is fixed).
    if not dc.C_AVAILABLE:
        print("SKIP test_zero_d_sub_uses_c_kernel (C core not built)")
        return
    calls = []
    real = tensor_mod._broadcast_op_c

    def spy(a, b, rows, cols, op):
        calls.append((rows, cols, op))
        return real(a, b, rows, cols, op)

    tensor_mod._broadcast_op_c = spy
    try:
        row = Tensor([1.0, 2.0, 3.0, 4.0])
        m = Tensor([0.5], shape=())
        _ = row - m
        _ = m + row
        _ = m - row
    finally:
        tensor_mod._broadcast_op_c = real
    assert (4, 1, 1) in calls, f"zero-d sub call missing: {calls}"
    assert (4, 1, 0) in calls, f"reversed zero-d add call missing: {calls}"
    assert len(calls) == 2, f"() - row must keep Python, calls: {calls}"
    print("test_zero_d_sub_uses_c_kernel OK")


def test_zero_d_parity_c_vs_python():
    # C on vs off: the () operand is a float32 Tensor, not a Python
    # scalar, so both paths compute the same values and grads
    # exactly (no Day 28 1-ulp issue).
    if not dc.C_AVAILABLE:
        print("SKIP test_zero_d_parity_c_vs_python (C core not built)")
        return
    old = tensor_mod._C_AVAILABLE
    try:
        row = Tensor([1.0, -2.0, 3.5, 0.25], requires_grad=True)
        m = Tensor([0.75], shape=(), requires_grad=True)
        results = {}
        for use_c in (True, False):
            tensor_mod._C_AVAILABLE = use_c
            for t in (row, m):
                t.zero_grad()
            loss = ((row - m) + (m + row)).sum()
            loss.backward()
            results[use_c] = (list(loss._data),
                              list(row.grad._data),
                              list(m.grad._data))
        assert results[True][0] == results[False][0], "forward differs"
        assert results[True][1] == results[False][1], "row grad differs"
        assert results[True][2] == results[False][2], "m grad differs"
    finally:
        tensor_mod._C_AVAILABLE = old
    print("test_zero_d_parity_c_vs_python OK")


def test_zero_d_gradcheck():
    s = Tensor([0.75], shape=())
    assert gradcheck(lambda v: (v - s).sum(),
                     Tensor([1.0, -2.0, 3.5], requires_grad=True))
    assert gradcheck(lambda v: (s + v).sum(),
                     Tensor([1.0, -2.0, 3.5], requires_grad=True))
    print("test_zero_d_gradcheck OK")


def test_zero_d_zero_size():
    # An empty (0,) tensor minus a () tensor: empty in, empty out,
    # no crash in the kernel or the backward.
    x = Tensor([], shape=(0,), requires_grad=True)
    s = Tensor([1.25], shape=())
    out = x - s
    assert out.shape == (0,) and len(out._data) == 0
    out.sum().backward()
    assert x.grad is not None and len(x.grad._data) == 0
    print("test_zero_d_zero_size OK")


# -- nn.py constants via _from_raw (slice 4) --------------------------------

def test_sdpa_mask_uses_from_raw():
    # The causal mask is a constant built straight from the fresh
    # array: some _from_raw call must carry a (seq, seq) array
    # holding -1e9 (the masked positions).
    real = Tensor._from_raw
    calls = []

    def spy(data, shape):
        calls.append((tuple(shape), tuple(data)))
        return real(data, shape)

    Tensor._from_raw = spy
    try:
        q = Tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        k = Tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        v = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        _ = scaled_dot_product_attention(q, k, v, causal=True)
    finally:
        Tensor._from_raw = real
    # The mask data itself, exactly: 0 on/below the diagonal, -1e9
    # above it (the scores+mask output holds scores-1e9 instead,
    # so the exact list pins the mask construction, not the add).
    mask_data = (0.0, -1e9, -1e9, 0.0, 0.0, -1e9, 0.0, 0.0, 0.0)
    assert ((3, 3), mask_data) in calls, \
        f"mask _from_raw call missing: {calls}"
    print("test_sdpa_mask_uses_from_raw OK")


def test_cross_entropy_uses_from_raw():
    # The scalar max (shape ()) and the one-hot mask (shape
    # (classes,)) are constants built straight from fresh arrays.
    real = Tensor._from_raw
    calls = []

    def spy(data, shape):
        calls.append((tuple(shape), tuple(data)))
        return real(data, shape)

    Tensor._from_raw = spy
    try:
        logits = Tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])
        _ = CrossEntropyLoss().forward(logits, [2, 0])
    finally:
        Tensor._from_raw = real
    # The first () call is row 0's scalar max (3.0) — the row-1
    # sum also holds 3.0, but it comes later, so order pins it.
    first_scalar = next(c for c in calls if c[0] == ())
    assert first_scalar == ((), (3.0,)), \
        f"first scalar call wrong: {first_scalar}"
    assert ((), (0.5,)) in calls, f"second scalar-max missing: {calls}"
    assert ((3,), (0.0, 0.0, 1.0)) in calls, \
        f"one-hot mask call missing: {calls}"
    print("test_cross_entropy_uses_from_raw OK")


def test_sinusoidal_values():
    pe = sinusoidal_positional_encoding(2, 4)
    assert pe.shape == (2, 4)
    expected = []
    for pos in range(2):
        for i in range(4):
            denom = 10000.0 ** (2 * (i // 2) / 4)
            angle = pos / denom
            expected.append(math.sin(angle) if i % 2 == 0
                            else math.cos(angle))
    _close(_flat(pe), expected, tol=1e-6)
    # A constant: no grad, no parents.
    assert not pe.requires_grad and pe._prev == ()
    print("test_sinusoidal_values OK")


def test_sdpa_causal_and_ce_values():
    # Causal: changing token 1 must not move output row 0, but must
    # move it without the mask (the Day 8 causal pattern).
    q = Tensor([[1.0, 0.0], [0.0, 1.0]])
    k1 = Tensor([[1.0, 0.0], [0.0, 1.0]])
    k2 = Tensor([[1.0, 0.0], [5.0, 5.0]])
    v = Tensor([[1.0, 2.0], [3.0, 4.0]])
    r1 = scaled_dot_product_attention(q, k1, v, causal=True)
    r2 = scaled_dot_product_attention(q, k2, v, causal=True)
    assert list(r1._data[:2]) == list(r2._data[:2]), \
        "causal row 0 moved when token 1 changed"
    n1 = scaled_dot_product_attention(q, k1, v, causal=False)
    n2 = scaled_dot_product_attention(q, k2, v, causal=False)
    assert list(n1._data[:2]) != list(n2._data[:2]), \
        "non-causal row 0 should move when token 1 changes"
    # CrossEntropyLoss vs a manual stable log-softmax.
    logits = Tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])
    loss = CrossEntropyLoss().forward(logits, [2, 0])
    nll0 = math.log(math.exp(-2.0) + math.exp(-1.0) + 1.0)
    nll1 = math.log(3.0)
    assert abs(loss.item() - (nll0 + nll1) / 2.0) < 1e-6, \
        f"CE {loss.item()} vs manual {(nll0 + nll1) / 2.0}"
    print("test_sdpa_causal_and_ce_values OK")


# -- topo build skips non-requiring subtrees (slice 5) ----------------------

def _old_walk(loss):
    """The Day 28 iterative walk, verbatim (no skip)."""
    topo, visited = [], set()
    stack = [(loss, False)]
    while stack:
        node, done = stack.pop()
        if done:
            topo.append(node)
            continue
        if id(node) in visited:
            continue
        visited.add(id(node))
        stack.append((node, True))
        for p in reversed(node._prev):
            stack.append((p, False))
    return topo


def _run_old_backward(loss):
    """Tensor.backward with the Day 28 walk (no skip)."""
    if loss.grad is None:
        loss.grad = Tensor([1.0], shape=()).detach()
        loss._grad_shared = False
    for node in reversed(_old_walk(loss)):
        node._backward()


def _build_graph():
    x = Tensor([1.0, 2.0, 3.0, 4.0], shape=(2, 2), requires_grad=True)
    w = Tensor([0.5, -1.0, 2.0, 0.25], shape=(2, 2), requires_grad=True)
    const = Tensor([1.0, 2.0, 3.0, 4.0], shape=(2, 2))
    # The second term is a constant-only chain inside the graph.
    loss = ((x @ w) + const).sum() + (const * 0.0).sum()
    return x, w, const, loss


def test_build_skips_constant_subtree():
    # Old walk vs new walk on identical graphs: every grad must
    # match exactly, and the constant leaf's grad stays None on
    # both sides (no _bw closure ever writes it).
    x1, w1, c1, loss1 = _build_graph()
    _run_old_backward(loss1)
    x2, w2, c2, loss2 = _build_graph()
    loss2.backward()
    assert list(x1.grad._data) == list(x2.grad._data), "x grad differs"
    assert list(w1.grad._data) == list(w2.grad._data), "w grad differs"
    assert c1.grad is None and c2.grad is None, \
        "constant leaf must never get a grad"
    assert list(loss1.grad._data) == list(loss2.grad._data)
    print("test_build_skips_constant_subtree OK")


def test_build_nonrequiring_root():
    # backward() on a scalar built only from constants: no crash,
    # the root grad is set, and no other grad appears.
    a = Tensor([1.0, 2.0])
    loss = (a + Tensor([3.0, 4.0])).sum()
    assert not loss.requires_grad
    loss.backward()
    assert list(loss.grad._data) == [1.0]
    assert a.grad is None
    print("test_build_nonrequiring_root OK")


def test_build_fanout_with_constant():
    # Fan-out grads must survive the skip: dloss/da is 1 via c +
    # 2 via d = 3 (the Day 14 fan-out case), with a constant in
    # the graph.
    a = Tensor([1.0, 2.0], requires_grad=True)
    const = Tensor([10.0, 20.0])
    c = a + const
    d = a * 2.0
    (c + d).sum().backward()
    _close(_flat(a.grad), [3.0, 3.0])
    assert const.grad is None
    print("test_build_fanout_with_constant OK")


if __name__ == "__main__":
    test_getitem_forward_uses_new_raw()
    test_sum_reshape_gather_rows_use_new_raw()
    test_exp_log_neg_cat_backward_uses_from_raw()
    test_converted_ops_gradcheck()
    test_zero_d_sub_uses_c_kernel()
    test_zero_d_parity_c_vs_python()
    test_zero_d_gradcheck()
    test_zero_d_zero_size()
    test_sdpa_mask_uses_from_raw()
    test_cross_entropy_uses_from_raw()
    test_sinusoidal_values()
    test_sdpa_causal_and_ce_values()
    test_build_skips_constant_subtree()
    test_build_nonrequiring_root()
    test_build_fanout_with_constant()
    print("day29 tests OK")
