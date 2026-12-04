"""Day 19 tests (Month 6 — C mul grads, C accumulation, tape leaf
construction, deep-MLP tape profile).

    python3 tests/test_day19.py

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


# -- C elementwise-mul grads (slice 1) ------------------------------------

def test_c_mul_grads_match():
    # The C mul-grad kernel (one call for G * B and G * A) matches
    # hand-computed products on 1-d, 2-d and scalar shapes, and
    # returns empty grads for n = 0.
    if not dc.C_AVAILABLE:
        print("SKIP test_c_mul_grads_match (C core not built)")
        return
    g = array("f", [1.0, -2.0, 0.5])
    a = array("f", [2.0, 3.0, -4.0])
    b = array("f", [0.5, -1.0, 2.0])
    ga, gb = dc.mul_grads_c(g, a, b, 3)
    _close(ga, [0.5, 2.0, 1.0])
    _close(gb, [2.0, -6.0, -2.0])
    # 2-d flat (4 elements) + a 0-d scalar case.
    g2 = array("f", [1.0, 2.0, 3.0, 4.0])
    a2 = array("f", [1.0, 0.0, -1.0, 2.0])
    b2 = array("f", [5.0, 5.0, 5.0, 5.0])
    ga2, gb2 = dc.mul_grads_c(g2, a2, b2, 4)
    _close(ga2, [5.0, 10.0, 15.0, 20.0])
    _close(gb2, [1.0, 0.0, -3.0, 8.0])
    ga0, gb0 = dc.mul_grads_c(array("f"), array("f"), array("f"), 0)
    assert len(ga0) == 0 and len(gb0) == 0
    print("test_c_mul_grads_match OK")


def test_mul_backward_uses_c_grads():
    # Same grads through the public op whether the C path or the
    # Python fallback runs, and the C path is actually taken when
    # the core is built (a spy counts the kernel calls).
    if not dc.C_AVAILABLE:
        print("SKIP test_mul_backward_uses_c_grads (C core not built)")
        return
    a = Tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]], requires_grad=True)
    b = Tensor([[0.5, -1.0, 2.0], [3.0, 1.0, -0.5]], requires_grad=True)
    calls = []
    real = tensor_mod._mul_grads_c

    def spy(g, av, bv, n):
        calls.append(n)
        return real(g, av, bv, n)

    tensor_mod._mul_grads_c = spy
    try:
        (a * b).sum().backward()
    finally:
        tensor_mod._mul_grads_c = real
    assert calls == [6], f"C mul_grads not called once: {calls}"
    _close(list(a.grad._data), [0.5, -1.0, 2.0, 3.0, 1.0, -0.5])
    _close(list(b.grad._data), [1.0, 2.0, 3.0, -1.0, 0.5, 2.0])
    # Same grads with the Python fallback forced on.
    a2 = Tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]], requires_grad=True)
    b2 = Tensor([[0.5, -1.0, 2.0], [3.0, 1.0, -0.5]], requires_grad=True)
    tensor_mod._C_AVAILABLE = False
    try:
        (a2 * b2).sum().backward()
    finally:
        tensor_mod._C_AVAILABLE = True
    _close(list(a2.grad._data), list(a.grad._data))
    _close(list(b2.grad._data), list(b.grad._data))
    # gradcheck exercises _bw end to end (C path, core built).
    assert gradcheck(lambda t: (t.reshape((1, 3)) * Tensor(
        [[2.0, -1.0, 0.5]])).sum(),
        Tensor([1.0, -2.0, 3.0], requires_grad=True))
    print("test_mul_backward_uses_c_grads OK")


def test_mul_broadcast_keeps_python_path():
    # (m, n) * (n,) row broadcast: shapes differ, so the C kernel
    # must not run (its contract is same-shape only) — the Python
    # path still gives the right grads, including the row reduction
    # for the broadcast operand.
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    b = Tensor([2.0, -1.0, 0.5], requires_grad=True)
    (a * b).sum().backward()
    _close(list(a.grad._data), [2.0, -1.0, 0.5, 2.0, -1.0, 0.5])
    _close(list(b.grad._data), [5.0, 7.0, 9.0])  # column sums
    # One-sided: only the other operand requires grad.
    a2 = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b2 = Tensor([[2.0, 0.0], [1.0, -1.0]], requires_grad=True)
    (a2 * b2).sum().backward()
    assert a2.grad is None
    _close(list(b2.grad._data), [1.0, 2.0, 3.0, 4.0])
    print("test_mul_broadcast_keeps_python_path OK")


# -- C in-place accumulation (slice 2) -----------------------------------

def test_c_accum_into_matches():
    # The C accum kernel (dst[i] += src[i]) matches the Python loop
    # bit-for-bit, and refuses mismatched lengths.
    if not dc.C_AVAILABLE:
        print("SKIP test_c_accum_into_matches (C core not built)")
        return
    dst = array("f", [1.0, -2.0, 0.5, 0.0])
    src = array("f", [0.5, 1.0, -2.5, 3.0])
    dc.accum_into_c(dst, src)
    _close(dst, [1.5, -1.0, -2.0, 3.0])
    dst2 = array("f", [1.0, 2.0])
    try:
        dc.accum_into_c(dst2, array("f", [1.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched lengths did not raise")
    print("test_c_accum_into_matches OK")


def test_accum_uses_c_path():
    # Tensor._accum's second accumulation goes through the C kernel
    # when built (a spy counts the calls), gives the same grads as
    # the Python loop, and the Day 16 copy-on-write aliasing rule
    # still holds with the C path on.
    if not dc.C_AVAILABLE:
        print("SKIP test_accum_uses_c_path (C core not built)")
        return
    a = Tensor([1.0, 2.0], requires_grad=True)
    b = Tensor([3.0, 4.0], requires_grad=True)
    c = a + b
    d = a * 2.0
    # Spy on the kernel: the fan-out into a needs one C accumulation
    # (second _accum call), the first takes ownership without a loop.
    calls = []
    real = tensor_mod._accum_into_c

    def spy(dst, src):
        calls.append(len(dst))
        return real(dst, src)

    tensor_mod._accum_into_c = spy
    try:
        (c.sum() + d.sum()).backward()
    finally:
        tensor_mod._accum_into_c = real
    assert calls == [2], f"C accum not called once: {calls}"
    _close(list(a.grad._data), [3.0, 3.0])  # 1 via c + 2 via d
    _close(list(c.grad._data), [1.0, 1.0])  # CoW kept c.grad at 1
    # Same grads with the Python loop forced on.
    a2 = Tensor([1.0, 2.0], requires_grad=True)
    b2 = Tensor([3.0, 4.0], requires_grad=True)
    c2 = a2 + b2
    d2 = a2 * 2.0
    tensor_mod._C_AVAILABLE = False
    try:
        (c2.sum() + d2.sum()).backward()
    finally:
        tensor_mod._C_AVAILABLE = True
    _close(list(a2.grad._data), list(a.grad._data))
    _close(list(c2.grad._data), list(c.grad._data))
    print("test_accum_uses_c_path OK")


def test_tape_accum_uses_c_path():
    # Tape._accum's second accumulation also goes through the C
    # kernel (pool grads are array('f')), with the same grads as
    # the Python loop — checked on a fan-out graph (a used twice).
    from darklearn.darkcore import CoreTensor, Tape
    if not dc.C_AVAILABLE:
        print("SKIP test_tape_accum_uses_c_path (C core not built)")
        return

    def run():
        tape = Tape()
        a = tape.leaf([1.0, 2.0])
        b = tape.leaf([3.0, 4.0])
        loss = ((a + b) + (a * 2.0)).sum()
        loss.backward()
        return list(a.grad), list(b.grad)

    ga_c, gb_c = run()
    _close(ga_c, [3.0, 3.0])
    _close(gb_c, [1.0, 1.0])
    dc.C_AVAILABLE = False
    try:
        ga_py, gb_py = run()
    finally:
        dc.C_AVAILABLE = True
    _close(ga_py, ga_c)
    _close(gb_py, gb_c)
    print("test_tape_accum_uses_c_path OK")


# -- tape leaf construction (slice 3) -----------------------------------

def test_leaf_from_array_matches_list():
    # A leaf built straight from an array('f') holds the same values
    # and trains to the same grads as one built from the equivalent
    # list — the array path only skips the list() conversion.
    from darklearn.darkcore import CoreTensor, Tape
    arr = array("f", [1.0, -2.0, 3.0, 0.5])
    lst = [1.0, -2.0, 3.0, 0.5]

    def run(data):
        tape = Tape()
        a = tape.leaf(data, shape=(4,))
        b = tape.leaf([2.0, 1.0, -1.0, 4.0], shape=(4,))
        loss = ((a * b) + a).sum()
        loss.backward()
        return list(a.grad), list(b.grad)

    ga_arr, gb_arr = run(arr)
    ga_lst, gb_lst = run(lst)
    _close(ga_arr, ga_lst)
    _close(gb_arr, gb_lst)
    _close(ga_arr, [3.0, 2.0, 0.0, 5.0])  # b + 1 elementwise
    print("test_leaf_from_array_matches_list OK")


def test_leaf_array_not_aliased():
    # The leaf owns its copy: mutating the source array after the
    # leaf is built (what the optimizer does to its weights every
    # step) must not change the leaf's values.
    from darklearn.darkcore import Tape
    src = array("f", [1.0, 2.0, 3.0])
    tape = Tape()
    leaf = tape.leaf(src, shape=(3,))
    src[0] = 99.0
    assert leaf.tolist() == [1.0, 2.0, 3.0], leaf.tolist()
    print("test_leaf_array_not_aliased OK")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)}/{len(tests)} Day 19 tests PASS")
