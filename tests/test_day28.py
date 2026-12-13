"""Day 28 tests (Month 6 — _new takes ownership of fresh arrays,
C mul forward for broadcast + scalar, iterative topo build,
in-place narrow scatter).

    python3 tests/test_day28.py

Runs with plain ``python3`` (no pytest needed), like the other
day files.
"""

import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darklearn import Tensor
from darklearn import tensor as tensor_mod
from darklearn.autograd import gradcheck


def _close(a, b, tol=1e-5):
    assert len(a) == len(b), f"length {len(a)} vs {len(b)}"
    for x, y in zip(a, b):
        assert abs(x - y) <= tol, f"{x} vs {y} (tol {tol})"


# -- _new takes ownership of a fresh array (slice 2) ------------------------

def test_new_takes_ownership_of_fresh_array():
    # The C-kernel forward sites pass a fresh array('f') to _new;
    # _new must take it over, not copy it — mutating the passed
    # array afterwards changes the Tensor (proves no copy).
    parent = Tensor([1.0, 2.0], shape=(2,), requires_grad=True)
    arr = array("f", [3.0, 4.0, 5.0, 6.0])
    out = parent._new(arr, (2, 2), (parent,), "add", lambda: None)
    assert out.shape == (2, 2)
    assert out.requires_grad
    assert out._prev == (parent,)
    assert out._op == "add"
    arr[0] = 99.0
    assert out._data[0] == 99.0, "expected _new to alias the array"
    print("test_new_takes_ownership_of_fresh_array OK")


def test_new_list_still_copies():
    # Lists keep the old path: __init__ copies, so mutating the
    # list afterwards must not touch the Tensor.
    parent = Tensor([1.0, 2.0], shape=(2,), requires_grad=True)
    flat = [3.0, 4.0, 5.0, 6.0]
    out = parent._new(flat, (2, 2), (parent,), "add", lambda: None)
    flat[0] = 99.0
    assert out._data[0] == 3.0, "expected _new(list) to copy"
    print("test_new_list_still_copies OK")


def test_new_array_grads_parity_and_gradcheck():
    # C-path forwards (add / mul / matmul_t) through _new(array)
    # must give the same values and grads as the Python path, and
    # gradcheck must pass — the _new change is construction-only.
    old = tensor_mod._C_AVAILABLE
    try:
        a = Tensor([1.0, 2.0, 3.0, 4.0], shape=(2, 2),
                   requires_grad=True)
        b = Tensor([0.5, -1.0, 2.0, 0.25], shape=(2, 2),
                   requires_grad=True)
        w = Tensor([1.0, 0.5, -0.5, 2.0], shape=(2, 2),
                   requires_grad=True)
        results = {}
        for use_c in (True, False):
            # Only True when the C core is actually built.
            tensor_mod._C_AVAILABLE = use_c and old
            for t in (a, b, w):
                t.zero_grad()
            loss = ((a + b) * w).matmul_t(w).sum()
            loss.backward()
            results[use_c] = (list(a.grad._data), list(b.grad._data),
                              list(w.grad._data), loss.item())
        _close(results[True][0], results[False][0])
        _close(results[True][1], results[False][1])
        _close(results[True][2], results[False][2])
        assert results[True][3] == results[False][3]
    finally:
        tensor_mod._C_AVAILABLE = old
    # Gradcheck on a C-path op through _new(array): same-shape mul
    # with the second operand fixed (gradcheck takes one tensor).
    x = Tensor([0.3, -0.7, 1.1, 0.2], shape=(2, 2), requires_grad=True)
    y = Tensor([0.9, 0.4, -0.2, 1.3], shape=(2, 2))
    assert gradcheck(lambda a: (a * y).sum(), x)
    print("test_new_array_grads_parity_and_gradcheck OK")


# -- C mul forward: broadcast + scalar (slice 3) ---------------------------

def test_mul_forward_uses_c_kernel():
    # (m, n) * (n,) broadcast -> (m, n, 2), reversed (n,) * (m, n)
    # -> (m, n, 2) with the operands swapped into the kernel's
    # (matrix, row) order. A spy counts the calls. Scalar mul does
    # NOT appear here — it goes through scalar_op_c (the
    # broadcast_op reuse rounded s to float32 first, a 1-ulp
    # difference; see test_scalar_forward_parity_nonexact).
    from darklearn import darkcore as dc
    if not dc.C_AVAILABLE:
        print("SKIP test_mul_forward_uses_c_kernel (C core not built)")
        return
    calls = []
    real = tensor_mod._broadcast_op_c

    def spy(a, b, rows, cols, op):
        calls.append((rows, cols, op, list(a)[:1], list(b)[:1]))
        return real(a, b, rows, cols, op)

    tensor_mod._broadcast_op_c = spy
    try:
        x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        b = Tensor([10.0, 20.0, 30.0])
        _ = x * 2.0           # scalar: scalar_op_c, not broadcast_op
        _ = x * b             # broadcast: rows=2, cols=3
        _ = b * x             # reversed: rows=2, cols=3, operands swapped
    finally:
        tensor_mod._broadcast_op_c = real
    assert calls == [(2, 3, 2, [1.0], [10.0]),
                     (2, 3, 2, [1.0], [10.0])], \
        f"broadcast_op calls wrong: {calls}"
    print("test_mul_forward_uses_c_kernel OK")


def test_mul_forward_parity_and_gradcheck():
    # Every mul case gives the same values and grads on the C path
    # and the Python path; gradcheck passes on the broadcast case.
    old = tensor_mod._C_AVAILABLE
    try:
        cases = []
        a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        b = Tensor([2.0, 3.0, 4.0], requires_grad=True)
        c = Tensor([[0.5, -1.0, 2.0], [1.5, 0.25, -0.5]],
                   requires_grad=True)
        for use_c in (True, False):
            tensor_mod._C_AVAILABLE = use_c and old
            for t in (a, b, c):
                t.zero_grad()
            (a * b).sum().backward()
            vals = (list((a * b)._data), list(a.grad._data),
                    list(b.grad._data))
            a.zero_grad()
            b.zero_grad()
            (b * a).sum().backward()
            vals += (list((b * a)._data), list(a.grad._data),
                     list(b.grad._data))
            a.zero_grad()
            b.zero_grad()
            (a * 2.5).sum().backward()
            vals += (list((a * 2.5)._data), list(a.grad._data))
            a.zero_grad()
            (a * c).sum().backward()
            vals += (list((a * c)._data), list(a.grad._data),
                     list(c.grad._data))
            cases.append(vals)
        for x, y in zip(cases[0], cases[1]):
            _close(x, y)
    finally:
        tensor_mod._C_AVAILABLE = old
    # Gradcheck on the broadcast case (second operand fixed).
    x = Tensor([[0.3, -0.7, 1.1], [0.2, 0.9, -0.4]], requires_grad=True)
    b = Tensor([1.5, 0.5, -2.0])
    assert gradcheck(lambda t: (t * b).sum(), x)
    print("test_mul_forward_parity_and_gradcheck OK")


def test_mul_toggle_between_forward_and_backward():
    # The safety case for the lazy expansion lists: forward with C
    # on, toggle C off, backward must still give the right grads
    # (the fallback builds the lists itself). Same for the reversed
    # orientation, whose backward is always the Python path.
    old = tensor_mod._C_AVAILABLE
    if not old:
        print("SKIP test_mul_toggle_between_forward_and_backward "
              "(C core not built)")
        return
    try:
        a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        b = Tensor([2.0, 3.0, 4.0], requires_grad=True)
        out = a * b
        tensor_mod._C_AVAILABLE = False
        out.sum().backward()
        _close(list(a.grad._data), [2.0, 3.0, 4.0, 2.0, 3.0, 4.0])
        _close(list(b.grad._data), [5.0, 7.0, 9.0])
        a.zero_grad()
        b.zero_grad()
        tensor_mod._C_AVAILABLE = True
        out2 = b * a
        tensor_mod._C_AVAILABLE = False
        out2.sum().backward()
        _close(list(a.grad._data), [2.0, 3.0, 4.0, 2.0, 3.0, 4.0])
        _close(list(b.grad._data), [5.0, 7.0, 9.0])
    finally:
        tensor_mod._C_AVAILABLE = old
    print("test_mul_toggle_between_forward_and_backward OK")


# -- scalar_op kernel: s stays a double (slice 3 fix) ---------------------

def test_c_scalar_op_matches():
    # The kernel must match the Python list comps EXACTLY (==, not a
    # tolerance) — including for non-exact scalars such as 1/sqrt(8)
    # and 0.1, where rounding s to float32 first would differ by
    # 1 ulp. All three ops, several sizes, zero size included.
    import math
    from darklearn import darkcore as dc
    if not dc.C_AVAILABLE:
        print("SKIP test_c_scalar_op_matches (C core not built)")
        return
    for s in (1.0 / math.sqrt(8), 0.1, -2.5, 1e-3, 0.0, 3.0):
        for n in (0, 1, 5, 128, 3072):
            vals = [0.25 * (i % 7) - 1.0 for i in range(n)]
            arr = array("f", vals)
            for op, fn in ((0, lambda x: x + s),
                           (1, lambda x: x - s),
                           (2, lambda x: x * s)):
                got = list(dc.scalar_op_c(arr, s, n, op))
                want = [float(fn(v)) for v in vals]
                # float32 rounding of the double result, exactly as
                # array("f", ...) does it in the Python path.
                want = list(array("f", want))
                assert got == want, \
                    f"scalar_op s={s} n={n} op={op} differs"
    print("test_c_scalar_op_matches OK")


def test_scalar_forward_uses_scalar_op():
    # Scalar add/sub/mul forwards call scalar_op_c (op 0/1/2);
    # scalar - tensor (rsub) keeps the Python path — the kernel
    # cannot express s - x.
    from darklearn import darkcore as dc
    if not dc.C_AVAILABLE:
        print("SKIP test_scalar_forward_uses_scalar_op (C core not built)")
        return
    calls = []
    real = tensor_mod._scalar_op_c

    def spy(x, s, n, op):
        calls.append((s, n, op))
        return real(x, s, n, op)

    tensor_mod._scalar_op_c = spy
    try:
        x = Tensor([1.0, 2.0, 3.0])
        _ = x + 0.5
        _ = x - 0.5
        _ = x * 0.5
        _ = 2.0 - x  # rsub: Python path, no call
    finally:
        tensor_mod._scalar_op_c = real
    assert calls == [(0.5, 3, 0), (0.5, 3, 1), (0.5, 3, 2)], \
        f"scalar_op calls wrong: {calls}"
    print("test_scalar_forward_uses_scalar_op OK")


def test_scalar_forward_parity_nonexact():
    # Regression test for the Day 28 train_tiny_lm move: with a
    # non-exact scalar (SDPA's 1/sqrt(8)) the C forward must give
    # the same values AND grads as the Python path, exactly —
    # the broadcast_op reuse rounded s to float32 and differed
    # by 1 ulp, moving epoch 1 from 10.1170 to 10.1171.
    import math
    old = tensor_mod._C_AVAILABLE
    try:
        s = 1.0 / math.sqrt(8)
        results = {}
        for use_c in (True, False):
            tensor_mod._C_AVAILABLE = use_c and old
            x = Tensor([1.0, -2.0, 0.5, 3.25], shape=(2, 2),
                       requires_grad=True)
            y = (x * s).sum() + (x + s).sum() + (x - s).sum()
            y.backward()
            results[use_c] = (list(x.grad._data), y.item())
        assert results[True][0] == results[False][0], \
            f"scalar grads differ: {results[True][0]} vs {results[False][0]}"
        assert results[True][1] == results[False][1]
    finally:
        tensor_mod._C_AVAILABLE = old
    print("test_scalar_forward_parity_nonexact OK")


# -- in-place narrow scatter (slice 5) -------------------------------------

def test_c_narrow_scatter_into_matches():
    # The into-kernel must match narrow_grad_c AND the Python
    # scatter exactly, in both dims, the 1-d case, and zero size.
    # The kernel zeroes dst itself, so a dirty dst must come out
    # clean outside the block too.
    from darklearn import darkcore as dc
    if not dc.C_AVAILABLE:
        print("SKIP test_c_narrow_scatter_into_matches (C core not built)")
        return
    cases = [
        (1, 5, 1, 1, 3), (1, 5, 1, 0, 5), (1, 5, 1, 0, 0),
        (4, 3, 0, 1, 2), (4, 3, 1, 0, 2), (2, 4, 1, 2, 2),
        (3, 3, 0, 0, 3), (1, 1, 1, 0, 1),
    ]
    for rows, cols, dim, start, length in cases:
        n_g = length * cols if dim == 0 else rows * length
        g = array("f", [0.25 * (i % 7) - 1.0 for i in range(n_g)])
        want = list(dc.narrow_grad_c(g, rows, cols, dim, start, length))
        dst = array("f", [9.0] * (rows * cols))
        dc.narrow_scatter_into_c(dst, g, rows, cols, dim, start, length)
        assert list(dst) == want, \
            f"scatter_into rows={rows} cols={cols} dim={dim} " \
            f"start={start} length={length} differs"
    print("test_c_narrow_scatter_into_matches OK")


def test_narrow_backward_uses_scatter_into():
    # Both _bw1 (1-d) and _bw2 (2-d) call scatter_into once per
    # backward, and the grad equals the Python scatter.
    from darklearn import darkcore as dc
    if not dc.C_AVAILABLE:
        print("SKIP test_narrow_backward_uses_scatter_into "
              "(C core not built)")
        return
    calls = []
    real = tensor_mod._narrow_scatter_into_c

    def spy(dst, g, rows, cols, dim, start, length):
        calls.append((rows, cols, dim, start, length))
        return real(dst, g, rows, cols, dim, start, length)

    tensor_mod._narrow_scatter_into_c = spy
    try:
        x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        y = x.narrow(0, 1, 1).sum()
        y.backward()
        x2 = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        y2 = x2.narrow(0, 1, 2).sum()
        y2.backward()
    finally:
        tensor_mod._narrow_scatter_into_c = real
    assert calls == [(2, 3, 0, 1, 1), (1, 3, 1, 1, 2)], \
        f"scatter_into calls wrong: {calls}"
    assert list(x.grad._data) == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    assert list(x2.grad._data) == [0.0, 1.0, 1.0]
    print("test_narrow_backward_uses_scatter_into OK")


def test_narrow_scatter_into_bit_identical():
    # C vs Python narrow backward, grads exactly equal in both
    # dims and the 1-d case.
    old = tensor_mod._C_AVAILABLE
    try:
        for shape, dim, start, length in (((6,), 0, 2, 3),
                                           ((4, 3), 0, 1, 2),
                                           ((4, 3), 1, 0, 2)):
            results = {}
            for use_c in (True, False):
                tensor_mod._C_AVAILABLE = use_c and old
                x = Tensor([0.5 * (i % 5) - 1.0
                            for i in range(6 if len(shape) == 1
                                           else 12)],
                           shape=shape, requires_grad=True)
                y = x.narrow(dim, start, length).sum()
                y.backward()
                results[use_c] = list(x.grad._data)
            assert results[True] == results[False], \
                f"narrow grads differ {shape} dim={dim}: " \
                f"{results[True]} vs {results[False]}"
    finally:
        tensor_mod._C_AVAILABLE = old
    print("test_narrow_scatter_into_bit_identical OK")


# -- iterative topo build (slice 4) ----------------------------------------

def test_build_deep_chain_no_recursion():
    # A 2,000-node chain: the recursive build hit Python's recursion
    # limit; the iterative build must complete it and give the right
    # grad (each +1.0 link passes the grad through unchanged).
    x = Tensor([2.0], shape=(1,), requires_grad=True)
    y = x
    for _ in range(2000):
        y = y + 1.0
    y.sum().backward()
    _close(list(x.grad._data), [1.0])
    print("test_build_deep_chain_no_recursion OK")


def test_build_fanout_grads():
    # Shared parents + fan-out: a is used by c and d, b by c and e —
    # the topo order must accumulate every path exactly once.
    a = Tensor([2.0, 3.0], shape=(2,), requires_grad=True)
    b = Tensor([5.0, 7.0], shape=(2,), requires_grad=True)
    c = a * b          # grad_a += b, grad_b += a
    d = a * 3.0        # grad_a += 3
    e = b + 1.0        # grad_b += 1
    loss = (c.sum() + d.sum() + e.sum())
    loss.backward()
    # a: b + 3 = [8, 10]; b: a + 1 = [3, 4]
    _close(list(a.grad._data), [8.0, 10.0])
    _close(list(b.grad._data), [3.0, 4.0])
    print("test_build_fanout_grads OK")


def test_build_order_matches_recursive():
    # The iterative build must visit nodes in the same post-order as
    # the old recursive build (parents before children, parents in
    # order) — otherwise the grad-accumulation order, and therefore
    # the last-ulp rounding on shared grads, could move. Compare
    # against a local copy of the old recursive algorithm on a
    # fan-out graph.
    a = Tensor([1.0, 2.0], shape=(2,), requires_grad=True)
    b = Tensor([3.0, 4.0], shape=(2,), requires_grad=True)
    c = a + b
    d = c * a
    e = d + b
    loss = e.sum()

    def recursive_build(node, topo, visited):
        if id(node) in visited:
            return
        visited.add(id(node))
        for p in node._prev:
            recursive_build(p, topo, visited)
        topo.append(node)

    topo_rec = []
    recursive_build(loss, topo_rec, set())

    # The library's order: recover it by running backward with a
    # probe — each node's _backward runs in reversed(topo) order,
    # so recording the call order and reversing it gives topo.
    # (The tensors are local to this test, so no restore is needed.)
    order = []
    for node in (loss, e, d, c, b, a):
        orig = node._backward
        node._backward = (lambda o=orig, n=node: (order.append(n), o())[1])
    loss.backward()
    topo_lib = list(reversed(order))
    assert [id(n) for n in topo_lib] == [id(n) for n in topo_rec], \
        "iterative topo order differs from recursive"
    print("test_build_order_matches_recursive OK")


def test_mul_zero_size():
    # Empty tensors: scalar mul and broadcast mul must not crash
    # on either path (the C kernel gets rows=0).
    old = tensor_mod._C_AVAILABLE
    try:
        for use_c in (True, False):
            tensor_mod._C_AVAILABLE = use_c and old
            x = Tensor([], shape=(0,), requires_grad=True)
            _close(list((x * 2.0)._data), [])
            a = Tensor([], shape=(0, 3), requires_grad=True)
            b = Tensor([1.0, 2.0, 3.0], requires_grad=True)
            _close(list((a * b)._data), [])
    finally:
        tensor_mod._C_AVAILABLE = old
    print("test_mul_zero_size OK")


if __name__ == "__main__":
    test_new_takes_ownership_of_fresh_array()
    test_new_list_still_copies()
    test_new_array_grads_parity_and_gradcheck()
    test_mul_forward_uses_c_kernel()
    test_mul_forward_parity_and_gradcheck()
    test_mul_toggle_between_forward_and_backward()
    test_mul_zero_size()
    test_c_scalar_op_matches()
    test_scalar_forward_uses_scalar_op()
    test_scalar_forward_parity_nonexact()
    test_c_narrow_scatter_into_matches()
    test_narrow_backward_uses_scatter_into()
    test_narrow_scatter_into_bit_identical()
    test_build_deep_chain_no_recursion()
    test_build_fanout_grads()
    test_build_order_matches_recursive()
    print("day28 tests OK")
