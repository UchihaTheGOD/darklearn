"""Day 27 tests (Month 6 — C Adam step, C clip_grad_norm_,
C narrow forward, _reduce_grad _from_raw).

    python3 tests/test_day27.py

Runs with plain ``python3`` (no pytest needed), like the other
day files.
"""

import math
import random
import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darklearn import Adam, AdamW, Tensor, clip_grad_norm_
from darklearn import darkcore as dc
from darklearn import optim as optim_mod
from darklearn import tensor as tensor_mod


def _params(seed=0, shapes=((384, 16), (16,), (8, 8), (1,))):
    rng = random.Random(seed)
    out = []
    for shape in shapes:
        n = 1
        for d in shape:
            n *= d
        p = Tensor([rng.gauss(0, 0.5) for _ in range(n)],
                   shape=shape, requires_grad=True)
        p.grad = Tensor([rng.gauss(0, 0.5) for _ in range(n)],
                        shape=shape)
        out.append(p)
    return out


def _run(opt_cls, use_c, steps=5, **kw):
    params = _params()
    opt = opt_cls(params, lr=0.05, **kw)
    old = optim_mod._C_AVAILABLE
    optim_mod._C_AVAILABLE = use_c and dc.C_AVAILABLE
    try:
        for _ in range(steps):
            opt.step()
    finally:
        optim_mod._C_AVAILABLE = old
    return ([list(p._data) for p in params],
            opt.state_dict())


# -- C Adam step (slice 1) --------------------------------------------------

def test_adam_c_python_bit_identical():
    # Params AND the float64 moments (via state_dict) must match
    # exactly across the toggle — the Day 25 bit-identity standard.
    for cls, kw in ((Adam, {}), (Adam, {"weight_decay": 0.1}),
                    (AdamW, {}), (AdamW, {"weight_decay": 0.0})):
        p_c, s_c = _run(cls, True, **kw)
        p_py, s_py = _run(cls, False, **kw)
        assert p_c == p_py, f"{cls.__name__} {kw}: params differ"
        assert s_c == s_py, f"{cls.__name__} {kw}: state differs"
    print("test_adam_c_python_bit_identical OK")


def test_adam_step_uses_c_kernel():
    if not dc.C_AVAILABLE:
        print("test_adam_step_uses_c_kernel OK (C not built, skipped)")
        return
    calls = []
    real = optim_mod._adam_step_c
    optim_mod._adam_step_c = lambda *a: (calls.append(a), real(*a))[1]
    try:
        params = _params(shapes=((4,), (3,)))
        Adam(params, lr=0.01).step()
        AdamW(params, lr=0.01).step()
    finally:
        optim_mod._adam_step_c = real
    assert len(calls) == 4, f"expected 4 kernel calls, got {len(calls)}"
    assert calls[0][-1] is False and calls[-1][-1] is True
    print("test_adam_step_uses_c_kernel OK")


def test_adam_state_roundtrip_and_zero_size():
    # state_dict/load_state_dict still plain lists of float64, and
    # a resumed optimizer steps bit-identically to a straight run.
    p1, s1 = _run(Adam, True, steps=3)
    params = _params()
    opt = Adam(params, lr=0.05)
    for _ in range(2):
        opt.step()
    state = opt.state_dict()
    assert all(isinstance(v, list) for v in state["m"].values())
    params2 = [Tensor(list(p._data), shape=p.shape,
                      requires_grad=True) for p in params]
    for q, p in zip(params2, params):
        q.grad = Tensor(list(p.grad._data), shape=p.shape)
    opt2 = Adam(params2, lr=0.999)
    opt2.load_state_dict(state)
    opt.step()
    opt2.step()
    assert [list(p._data) for p in params] == \
        [list(p._data) for p in params2]
    # Zero-size param: no crash on either path.
    empty = Tensor([], shape=(0,), requires_grad=True)
    empty.grad = Tensor([], shape=(0,))
    Adam([empty], lr=0.01).step()
    AdamW([empty], lr=0.01).step()
    print("test_adam_state_roundtrip_and_zero_size OK")


# -- C clip_grad_norm_ (slice 2) --------------------------------------------

def test_clip_c_python_bit_identical():
    # Norm AND scaled grads exact across the toggle, including
    # adversarial magnitudes where a naive sum differs from
    # CPython 3.12 sum()'s Neumaier compensation by ~1 ulp.
    def adversarial_params():
        rng = random.Random(99)
        params = _params(seed=3)
        for p in params:
            p.grad = Tensor(
                [rng.choice([1e-8, 1e8, 1.0, -3.7, 12345.0])
                 for _ in range(p.numel)], shape=p.shape)
        return params

    for max_norm in (1.0, 1e30, 0.0):
        results = []
        for use_c in (True, False):
            params = adversarial_params()
            old = optim_mod._C_AVAILABLE
            optim_mod._C_AVAILABLE = use_c and dc.C_AVAILABLE
            try:
                total = clip_grad_norm_(params, max_norm)
            finally:
                optim_mod._C_AVAILABLE = old
            results.append((total, [list(p.grad._data)
                                     for p in params]))
        assert results[0] == results[1], f"max_norm={max_norm} differs"
    # No grads / zero grads: 0.0, untouched.
    p = Tensor([1.0], shape=(1,), requires_grad=True)
    assert clip_grad_norm_([p], 1.0) == 0.0
    p.grad = Tensor([0.0], shape=(1,))
    assert clip_grad_norm_([p], 1.0) == 0.0
    print("test_clip_c_python_bit_identical OK")


def test_clip_uses_c_kernel():
    if not dc.C_AVAILABLE:
        print("test_clip_uses_c_kernel OK (C not built, skipped)")
        return
    calls = []
    real = optim_mod._clip_grads_c
    optim_mod._clip_grads_c = lambda *a: (calls.append(a), real(*a))[1]
    try:
        clip_grad_norm_(_params(shapes=((4,),)), 1.0)
    finally:
        optim_mod._clip_grads_c = real
    assert len(calls) == 1
    print("test_clip_uses_c_kernel OK")


# -- C narrow forward (slice 3) ---------------------------------------------

def test_narrow_fwd_c_python_bit_identical():
    # Forward values AND backward grads exact across the toggle,
    # 1-d / row block / column block / empty block.
    rng = random.Random(7)
    cases = [((16,), 0, 3, 8), ((8, 16), 0, 2, 4), ((8, 16), 1, 4, 8),
             ((16, 16), 0, 0, 8), ((8, 16), 1, 0, 0), ((8, 16), 0, 8, 0)]
    for shape, dim, start, length in cases:
        n = 1
        for d in shape:
            n *= d
        data = [rng.gauss(0, 1) for _ in range(n)]
        results = []
        for use_c in (True, False):
            x = Tensor(list(data), shape=shape, requires_grad=True)
            old = tensor_mod._C_AVAILABLE
            tensor_mod._C_AVAILABLE = use_c and dc.C_AVAILABLE
            try:
                out = x.narrow(dim, start, length)
                out.grad = Tensor([1.0] * out.numel, shape=out.shape)
                out._backward()
            finally:
                tensor_mod._C_AVAILABLE = old
            results.append((out.shape, list(out._data),
                            list(x.grad._data)))
        assert results[0] == results[1], f"{shape} dim{dim} differs"
    print("test_narrow_fwd_c_python_bit_identical OK")


def test_narrow_fwd_uses_c_kernel():
    if not dc.C_AVAILABLE:
        print("test_narrow_fwd_uses_c_kernel OK (C not built, skipped)")
        return
    calls = []
    real = tensor_mod._narrow_fwd_c
    tensor_mod._narrow_fwd_c = lambda *a: (calls.append(a), real(*a))[1]
    try:
        Tensor([float(i) for i in range(16)], shape=(16,)).narrow(0, 2, 4)
        Tensor([float(i) for i in range(64)],
               shape=(8, 8)).narrow(1, 2, 4)
    finally:
        tensor_mod._narrow_fwd_c = real
    assert len(calls) == 2
    print("test_narrow_fwd_uses_c_kernel OK")


# -- _reduce_grad _from_raw + C scalar sum (slice 4) ------------------------

def test_reduce_grad_c_python_bit_identical():
    # Same-shape pass-through, row-reduce and scalar-sum exact
    # across the toggle (scalar sum is Neumaier in both paths).
    rng = random.Random(11)
    for grad_shape, target in (((8, 16), (8, 16)), ((8, 16), (16,)),
                               ((8, 384), (384,)), ((8, 384), ()),
                               ((16,), ())):
        n = 1
        for d in grad_shape:
            n *= d
        data = [rng.choice([1e-8, 1e8, 1.0, -3.7, rng.gauss(0, 1)])
                for _ in range(n)]
        results = []
        for use_c in (True, False):
            grad = Tensor(list(data), shape=grad_shape)
            holder = Tensor([0.0] * max(1, n), shape=grad_shape)
            old = tensor_mod._C_AVAILABLE
            tensor_mod._C_AVAILABLE = use_c and dc.C_AVAILABLE
            try:
                out = holder._reduce_grad(grad, target)
            finally:
                tensor_mod._C_AVAILABLE = old
            results.append((out.shape, list(out._data),
                            out is grad))
        assert results[0] == results[1], f"{grad_shape}->{target} differs"
    print("test_reduce_grad_c_python_bit_identical OK")


def test_sum_all_matches_python_sum():
    if not dc.C_AVAILABLE:
        print("test_sum_all_matches_python_sum OK (C not built, skipped)")
        return
    rng = random.Random(5)
    for _ in range(50):
        vals = array("f", [rng.choice([1e-8, 1e8, 1.0, -3.7, 12345.0])
                           for _ in range(rng.randint(0, 500))])
        assert dc.sum_all_c(vals, len(vals)) == \
            sum(float(x) for x in vals)
    print("test_sum_all_matches_python_sum OK")


def test_reduce_grad_bad_target_still_raises():
    # _from_raw skips __init__ validation; the row-reduce branch
    # must still reject a target whose length is not the column
    # count (regression caught by test_day21 in the full suite).
    g = Tensor([[1.0, 2.0], [3.0, 4.0]])
    for use_c in (True, False):
        old = tensor_mod._C_AVAILABLE
        tensor_mod._C_AVAILABLE = use_c and dc.C_AVAILABLE
        try:
            g._reduce_grad(g, (3,))
        except ValueError:
            pass
        else:
            raise AssertionError("bad reduction did not raise")
        finally:
            tensor_mod._C_AVAILABLE = old
    print("test_reduce_grad_bad_target_still_raises OK")


if __name__ == "__main__":
    test_adam_c_python_bit_identical()
    test_adam_step_uses_c_kernel()
    test_adam_state_roundtrip_and_zero_size()
    test_clip_c_python_bit_identical()
    test_clip_uses_c_kernel()
    test_narrow_fwd_c_python_bit_identical()
    test_narrow_fwd_uses_c_kernel()
    test_reduce_grad_c_python_bit_identical()
    test_sum_all_matches_python_sum()
    test_reduce_grad_bad_target_still_raises()
    print("day27 tests OK")
