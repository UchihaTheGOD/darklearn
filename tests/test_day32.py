"""Day 32 tests (Month 6 — getitem row backward via C scatter,
tuple-free backward walk, _reduce_grad same-shape inlining).

    python3 tests/test_day32.py

Runs with plain ``python3`` (no pytest needed), like the other
day files.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darklearn import Tensor
from darklearn import tensor as tensor_mod
from darklearn.autograd import gradcheck


def _flat(t):
    return list(t._data)


def _with_c(flag, fn):
    old = tensor_mod._C_AVAILABLE
    tensor_mod._C_AVAILABLE = flag and old
    try:
        return fn()
    finally:
        tensor_mod._C_AVAILABLE = old


# -- getitem row backward (slice 1) ------------------------------------------

def test_getitem_row_grad_exact():
    x = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
               requires_grad=True)
    (x[1] * Tensor([10.0, 100.0])).sum().backward()
    assert x.grad.tolist() == [[0.0, 0.0], [10.0, 100.0], [0.0, 0.0]]
    print("test_getitem_row_grad_exact OK")


def test_getitem_row_c_python_bit_identical():
    def run():
        x = Tensor.randn((8, 384), seed=3, requires_grad=True)
        (x[5] * 1.5).sum().backward()
        return _flat(x.grad)
    assert _with_c(True, run) == _with_c(False, run)
    print("test_getitem_row_c_python_bit_identical OK")


def test_getitem_row_negative_and_accumulation():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    # Same row gathered twice (once via -1): grads add.
    (x[-1].sum() + x[1].sum() * 2.0).backward()
    assert x.grad.tolist() == [[0.0, 0.0], [3.0, 3.0]]
    print("test_getitem_row_negative_and_accumulation OK")


def test_getitem_row_backward_uses_c_scatter():
    if not tensor_mod._C_AVAILABLE:
        print("test_getitem_row_backward_uses_c_scatter OK (no C)")
        return
    calls = []
    orig = tensor_mod._narrow_scatter_into_c

    def counting(dst, g, rows, cols, dim, start, length):
        calls.append((rows, cols, dim, start, length))
        return orig(dst, g, rows, cols, dim, start, length)

    tensor_mod._narrow_scatter_into_c = counting
    try:
        x = Tensor.randn((8, 384), seed=1, requires_grad=True)
        x[3].sum().backward()
    finally:
        tensor_mod._narrow_scatter_into_c = orig
    assert calls == [(8, 384, 0, 3, 1)], calls
    print("test_getitem_row_backward_uses_c_scatter OK")


def test_getitem_row_gradcheck():
    x = Tensor.randn((12,), seed=5, requires_grad=True)
    assert gradcheck(lambda t: (t.reshape((3, 4))[1] ** 2).sum(), x)
    print("test_getitem_row_gradcheck OK")


def test_getitem_element_1d_unchanged():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    (x[-2] * 4.0).backward()
    assert _flat(x.grad) == [0.0, 4.0, 0.0]
    print("test_getitem_element_1d_unchanged OK")


# -- backward walk (slice 2) --------------------------------------------------

def _recursive_topo(root):
    topo, visited = [], set()

    def build(node):
        if id(node) in visited:
            return
        visited.add(id(node))
        for p in node._prev:
            build(p)
        topo.append(node)

    build(root)
    return topo


def test_walk_topo_matches_recursive_random_dags():
    # Probe every node's _backward (leaves included — a replaced
    # _backward must still run) and compare the recovered topo
    # order against the old recursive build, on random DAGs with
    # heavy fan-out (shared parents are where a marker-stack walk
    # can go wrong).
    for trial in range(60):
        rng = random.Random(trial)
        nodes = [Tensor([1.0], requires_grad=True)]
        for _ in range(30):
            a, b = rng.choice(nodes), rng.choice(nodes)
            nodes.append(a * b + a if rng.random() < 0.5 else a + b)
        root = nodes[-1].sum()
        # Collect every reachable node.
        seen, stack = set(), [root]
        while stack:
            n = stack.pop()
            if id(n) in seen:
                continue
            seen.add(id(n))
            stack.extend(n._prev)
            orig = n._backward
            n._backward = (lambda o=orig, node=n:
                           (order.append(node), o())[1])
        order = []
        root.backward()
        topo_lib = list(reversed(order))
        topo_rec = _recursive_topo(root)
        assert [id(n) for n in topo_lib] == [id(n) for n in topo_rec], \
            f"trial {trial}"
    print("test_walk_topo_matches_recursive_random_dags OK")


def test_walk_diamond_grads():
    a = Tensor([2.0], requires_grad=True)
    b = a * 3.0
    c = a + 1.0
    loss = (b * c).sum()  # d/da (3a)(a+1) = 6a + 3 = 15 at a=2
    loss.backward()
    assert _flat(a.grad) == [15.0]
    print("test_walk_diamond_grads OK")


def test_walk_deep_chain_no_recursion():
    x = Tensor([1.0], requires_grad=True)
    y = x
    for _ in range(5000):
        y = y * 1.0 + 0.0
    y.sum().backward()
    assert _flat(x.grad) == [1.0]
    print("test_walk_deep_chain_no_recursion OK")


def test_walk_cat_many_parents():
    parts = [Tensor([float(i)], requires_grad=True) for i in range(5)]
    out = Tensor.cat(parts)
    (out * Tensor([1.0, 2.0, 3.0, 4.0, 5.0])).sum().backward()
    assert [_flat(p.grad) for p in parts] == \
        [[1.0], [2.0], [3.0], [4.0], [5.0]]
    print("test_walk_cat_many_parents OK")


def test_walk_non_requiring_subtree_skipped():
    const = Tensor([3.0, 4.0])  # no grad
    x = Tensor([1.0, 2.0], requires_grad=True)
    loss = ((const * 2.0) + x).sum()
    loss.backward()
    assert _flat(x.grad) == [1.0, 1.0]
    assert const.grad is None
    print("test_walk_non_requiring_subtree_skipped OK")


# -- _reduce_grad inlining (slice 3) ------------------------------------------

def test_add_same_shape_aliasing_copy_on_write():
    # The Day 16 invariant, through the inlined identity: a.grad
    # accumulates from both paths, c.grad is never rewritten.
    a = Tensor([1.0], requires_grad=True)
    b = Tensor([10.0], requires_grad=True)
    c = a + b
    d = a * 2.0
    (c.sum() + d.sum()).backward()
    assert _flat(a.grad) == [3.0]
    assert _flat(c.grad) == [1.0]
    print("test_add_same_shape_aliasing_copy_on_write OK")


def test_broadcast_add_sub_reduce_still_works():
    x = Tensor.randn((4, 3), seed=2, requires_grad=True)
    bias = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    (x + bias).sum().backward()
    assert _flat(bias.grad) == [4.0, 4.0, 4.0]
    bias.zero_grad()
    x.zero_grad()
    (x - bias).sum().backward()
    assert _flat(bias.grad) == [-4.0, -4.0, -4.0]
    # 0-d operand: scalar-sum reduction.
    s = Tensor([2.0], shape=(), requires_grad=True)
    (x - s).sum().backward()
    assert _flat(s.grad) == [-12.0]
    print("test_broadcast_add_sub_reduce_still_works OK")


def test_sub_same_shape_grads():
    a = Tensor([5.0, 7.0], requires_grad=True)
    b = Tensor([1.0, 2.0], requires_grad=True)
    ((a - b) * Tensor([3.0, 4.0])).sum().backward()
    assert _flat(a.grad) == [3.0, 4.0]
    assert _flat(b.grad) == [-3.0, -4.0]
    print("test_sub_same_shape_grads OK")


def test_mul_c_grad_not_marked_shared():
    # Fresh C grads are already target-shape: no identity
    # _reduce_grad call and no _shared marking, so a second
    # accumulation adds in place instead of copy-on-write copying.
    def run():
        a = Tensor([2.0, 3.0], requires_grad=True)
        b = Tensor([5.0, 7.0], requires_grad=True)
        loss = (a * b).sum() + (a * 10.0).sum()
        loss.backward()
        return _flat(a.grad), a._grad_shared
    grad, shared = run()
    assert grad == [15.0, 17.0]
    if tensor_mod._C_AVAILABLE:
        assert shared is False
    print("test_mul_c_grad_not_marked_shared OK")


def test_mul_broadcast_grads_unchanged():
    x = Tensor.randn((4, 3), seed=4, requires_grad=True)
    gamma = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    (x * gamma).sum().backward()
    rows = x.tolist()
    expect = [sum(rows[r][c] for r in range(4)) for c in range(3)]
    for got, want in zip(_flat(gamma.grad), expect):
        assert abs(got - want) < 1e-5, (got, want)
    print("test_mul_broadcast_grads_unchanged OK")


if __name__ == "__main__":
    test_getitem_row_grad_exact()
    test_getitem_row_c_python_bit_identical()
    test_getitem_row_negative_and_accumulation()
    test_getitem_row_backward_uses_c_scatter()
    test_getitem_row_gradcheck()
    test_getitem_element_1d_unchanged()
    test_walk_topo_matches_recursive_random_dags()
    test_walk_diamond_grads()
    test_walk_deep_chain_no_recursion()
    test_walk_cat_many_parents()
    test_walk_non_requiring_subtree_skipped()
    test_add_same_shape_aliasing_copy_on_write()
    test_broadcast_add_sub_reduce_still_works()
    test_sub_same_shape_grads()
    test_mul_c_grad_not_marked_shared()
    test_mul_broadcast_grads_unchanged()
    print("16/16 Day 32 tests passed")
