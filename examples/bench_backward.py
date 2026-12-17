"""Benchmark DarkCore backward + fused SGD step (Day 13, Month 6).

Times the two things Day 13 optimises, on fixed graphs, so the
before/after numbers are comparable:

- tape backward on ``((a * b + c).relu() @ W).sum()`` — the graph
  whose small grad temporaries (add/mul/relu/sum) were pooled in
  Day 13. Day 14: the matmul grads in that backward now come from
  one C call (``matmul_grads``: G @ B.T and A.T @ G together) when
  the C core is built, instead of two transposes + two
  ``matmul_rows_into`` calls. Baseline measured 2026-11-28 *before*
  the pooling change: 0.45 ms/step at (8,16)@(16,8), 4.83 ms/step
  at (32,32)@(32,32).
- ``fused_sgd_step`` over a small model's params (Python loop, and
  the C core once Day 13 wires it in).
- ``Tensor.matmul_t`` forward+backward (Day 16): the C grad path
  (``matmul_t_grads``: G @ B and G.T @ A in one call) vs the Python
  loops, A/B'd in one process by toggling ``tensor._C_AVAILABLE``.
  Day 15 per-call numbers (forward+backward, same shapes):
  (8,16)@(16,16) 1.08 ms, (8,16)@(384,16) 29.08 ms,
  (8,64)@(16,64) 4.66 ms.
- ``Tensor.matmul_t`` forward only (Day 17): the C forward
  (``matmul_t``: A @ B.T, double accumulation, no transposed copy)
  vs the Python triple loop, same toggle. Day 16's profile made
  this forward the top cProfile sink (13.5s own over 6,030 calls
  in one epoch), so this section is the number that decides
  whether the C forward moved the epoch.
- one fused linear+ReLU layer (Day 20): the fused backward's
  two Python ``matmul_rows_into`` calls + transpose vs one C
  ``matmul_t_grads`` call for both grads, A/B'd by toggling
  ``darkcore.C_AVAILABLE``. Day 19's deep-MLP profile made the
  fused backward the tape step's cost (2.44 ms vs 0.61 ms for
  the composed form, in isolation) — this section is the
  number that decides whether the C grads close that gap.
- plain ``Tensor.__matmul__`` (Day 20): the C forward
  (``matmul_fwd``: A @ B, double accumulation) + the C grads
  (``matmul_grads``) vs the Python triple loops, same toggle.
  Day 19's profile made the plain-matmul backward the epoch's
  top sink (1.71s own over 3,216 calls — SDPA's ``weights @ v``
  and the MHA out-projection), so these sections are the
  numbers that decide whether the C paths move the epoch.
- one fused tape GELU (Day 22): the fused GELU backward's
  Python loop vs one C ``gelu_grads`` call (the analytic
  derivative from the saved tanh), A/B'd by toggling
  ``darkcore.C_AVAILABLE``. Day 21's per-op tape table made
  the GELU backward the biggest remaining Python branch in a
  tape TransformerBlock step (0.166 ms in isolation, 4.2% of
  a 3.94 ms step) — this section is the number that decides
  whether the C grads close that gap.
- broadcast mul (Day 24): the (m, n) * (n,) LayerNorm gamma
  backward — one C ``mul_grads_broadcast`` call for both grads
  vs two Python list comps over expanded lists plus a row
  reduction, same toggle. Day 24's mul-site profile found
  1,608 of the epoch's 2,010 muls are this broadcast, and the
  same-shape ``mul_grads`` kernel does not cover them.
- LayerNorm forward (Day 25): the per-row mean/var loops in
  ``Tensor.layer_norm`` vs one C ``layer_norm_fwd`` call
  (out + saved x_hat + per-row inv_std together), A/B'd by
  toggling ``tensor._C_AVAILABLE``. Day 24's forward profile
  made layer_norm the forward phase's top own-time sink
  (0.400s over 1,608 calls per tiny-LM epoch).
- softmax backward (Day 25): the per-slice Jacobian loops in
  ``Tensor.softmax._bw`` vs one C ``softmax_grads`` call (row-
  or column-wise), same toggle. Day 24's backward profile made
  ``softmax._bw`` the #2 backward sink (0.200s cumulative over
  1,608 calls per tiny-LM epoch — only the construction went on
  Day 24).
- Adam step + clip (Day 27): the ``optim.Adam.step`` Python loop
  and ``clip_grad_norm_``'s generator-sum norm vs one C
  ``adam_step`` call per param + one C ``clip_grads`` call for
  all grads, A/B'd by toggling ``optim._C_AVAILABLE``. Day 26's
  profile made clip+step (0.65s, 35.7% of the epoch) bigger than
  backward; inside it Adam was ~70%, clip most of the rest,
  zero_grad free.
- narrow forward (Day 27): the list-comp slice in
  ``Tensor.narrow`` vs one C ``narrow_fwd`` copy + ``_new_raw``
  construction, same toggle as below. Day 26's forward profile
  made narrow the forward phase's top sink (0.376s cumulative
  over 6,432 calls per tiny-LM epoch).
- narrow backward (Day 25): the scatter loops in
  ``Tensor.narrow._bw1`` / ``_bw2`` vs one C ``narrow_grad``
  call (a plain copy into a zeroed buffer — bit-identical to
  the Python scatter), same toggle. Day 24's backward profile
  made ``narrow._bw2`` the top backward sink (0.214s cumulative
  over 6,432 calls per tiny-LM epoch — the loops remain after
  Day 22 moved the construction to ``_from_raw``).

    python3 examples/bench_backward.py

Nothing here trains a model — it is a timing harness, and it prints
real measured milliseconds, not estimates.
"""

import sys
import time
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darklearn import Tensor
from darklearn import darkcore as dc
from darklearn import optim as optim_mod
from darklearn import tensor as tensor_mod
from darklearn import Adam, clip_grad_norm_
from darklearn.darkcore import Tape, fused_linear_relu

# Baseline (pre-pooling, 2026-11-28, this VM):
BASELINE_BACKWARD = {(8, 16, 8): 0.45, (32, 32, 32): 4.83}


def _time_matmul_t_fwd(m, k, n, reps):
    """Forward of ``a.matmul_t(b)`` only, ms per call.

    No grads (``requires_grad=False``), so the graph nodes are
    built but no backward runs — this isolates the forward loops
    the Day 17 C kernel replaces.
    """
    a = Tensor.randn((m, k), seed=0)
    b = Tensor.randn((n, k), seed=1)
    t0 = time.perf_counter()
    for _ in range(reps):
        a.matmul_t(b)
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_matmul_t(m, k, n, reps):
    """Forward + backward of ``a.matmul_t(b)`` summed, ms per call."""
    a = Tensor.randn((m, k), seed=0, requires_grad=True)
    b = Tensor.randn((n, k), seed=1, requires_grad=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        a.zero_grad()
        b.zero_grad()
        a.matmul_t(b).sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_matmul_fwd(m, k, n, reps):
    """Forward of ``a @ b`` only, ms per call.

    No grads (``requires_grad=False``), so the graph nodes are
    built but no backward runs — this isolates the forward loops
    the Day 20 C kernel replaces.
    """
    a = Tensor.randn((m, k), seed=0)
    b = Tensor.randn((k, n), seed=1)
    t0 = time.perf_counter()
    for _ in range(reps):
        a @ b
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_matmul(m, k, n, reps):
    """Forward + backward of ``a @ b`` summed, ms per call."""
    a = Tensor.randn((m, k), seed=0, requires_grad=True)
    b = Tensor.randn((k, n), seed=1, requires_grad=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        a.zero_grad()
        b.zero_grad()
        (a @ b).sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_mul(m, n, reps):
    """Forward + backward of ``a * b`` summed, ms per call.

    Same-shape elementwise mul — the case the Day 19 C kernel
    (``mul_grads``: G * B and G * A in one call) covers. The
    (m, n) * (n,) broadcast case has its own helper below
    (Day 24), and the reversed (n,) * (m, n) orientation keeps
    the Python backward path (its forward went C on Day 28).
    """
    a = Tensor.randn((m, n), seed=0, requires_grad=True)
    b = Tensor.randn((m, n), seed=1, requires_grad=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        a.zero_grad()
        b.zero_grad()
        (a * b).sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_mul_broadcast(m, n, reps):
    """Forward + backward of ``a * b`` summed, ms per call, where
    ``a`` is (m, n) and ``b`` is (n,) — the LayerNorm gamma
    broadcast.

    Day 24's mul-site profile found 1,608 of the epoch's 2,010
    muls are this case, and the same-shape ``mul_grads`` kernel
    does not cover them. The C path is one ``broadcast_op`` call
    for the forward (Day 28) plus one ``mul_grads_broadcast``
    call for both grads; the Python path is two list comps over
    expanded lists plus a row reduction.
    """
    a = Tensor.randn((m, n), seed=0, requires_grad=True)
    b = Tensor.randn((n,), seed=1, requires_grad=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        a.zero_grad()
        b.zero_grad()
        (a * b).sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_accum(n, reps):
    """Repeated ``Tensor._accum`` into an existing grad, ms per call.

    The Day 19 C kernel (``accum``: dst[i] += src[i] in one call)
    vs the Python ``+=`` loop — the Day 18 profile made ``_accum``
    the second cProfile sink of a tiny-LM epoch (1.40s own over
    67,887 calls). Each call adds the same ones-grad, so the values
    grow but the per-call work is identical.
    """
    t = Tensor.zeros((n,), requires_grad=True)
    t.grad = Tensor.zeros((n,))
    g = Tensor.ones((n,))
    t0 = time.perf_counter()
    for _ in range(reps):
        t._accum(g)
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_reduce_rows(m, n, reps):
    """Forward + backward of ``(x + b).sum()`` with a (n,) bias, ms per call.

    The bias grad is the (m, n) -> (n,) row reduction — the case the
    Day 21 C kernel (``reduce_rows``: column sums in one call) covers.
    The caller toggles ``tensor._C_AVAILABLE`` to A/B it in one process.
    """
    x = Tensor.randn((m, n), seed=0)
    b = Tensor.randn((n,), seed=1, requires_grad=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        b.zero_grad()
        (x + b).sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_scalar_mul(m, n, reps):
    """Forward + backward of ``(x * 0.5).sum()``, ms per call.

    The Day 23 C kernel (``scalar_grad``: g * s in one call) vs the
    Python list comp in the ``mul_scalar`` backward — Day 22's
    profile made that closure the backward phase's top sink
    (0.191s own over 4,020 calls per tiny-LM epoch). The forward
    list comp is the same on both sides; the caller toggles
    ``tensor._C_AVAILABLE`` to A/B the backward in one process.
    """
    x = Tensor.randn((m, n), seed=0, requires_grad=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        x.zero_grad()
        (x * 0.5).sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_zero_d(n, reps):
    """Forward + backward of ``(x - s).sum()`` (n,) - () Tensor, ms/call.

    The Day 29 C path (``broadcast_op`` with cols=1) vs the Python
    path (the 0-d expansion list in ``_broadcast_add`` plus the zip
    list comp). The () operand is a float32 Tensor, not a Python
    scalar, so both paths compute the same float32 values — the
    Day 28 scalar warning does not apply here. The shapes are the
    CrossEntropyLoss shapes from the Day 29 profile (804 calls /
    41.42 ms per epoch, the only Python path left in add/sub). The
    caller toggles ``tensor._C_AVAILABLE`` to A/B it in one process.
    """
    x = Tensor.randn((n,), seed=0, requires_grad=True)
    s = Tensor([1.25], shape=())
    t0 = time.perf_counter()
    for _ in range(reps):
        x.zero_grad()
        (x - s).sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_unary(op, m, n, reps):
    """Forward + backward of ``(x.<op>()).sum()``, ms per call.

    The Day 30 C path (``unary_fwd`` forward + ``unary_grads``
    backward, one call each) vs the Python list comps. ``op`` is
    "exp", "log", "neg" or "tanh". The log input is shifted to
    (0.5, 1.5) before timing (``Tensor.rand`` gives [0, 1), and
    log would raise on a non-positive value — the same ValueError
    both paths raise). The shapes are the CrossEntropyLoss shapes
    from the Day 29 profile (exp/log/neg at 402 calls each per
    epoch, on (8, 384) rows). The caller toggles
    ``tensor._C_AVAILABLE`` to A/B it in one process.
    """
    x = Tensor.rand((m, n), seed=0, requires_grad=True)
    if op == "log":
        x = x + 0.5
    fn = {"exp": lambda t: t.exp(), "log": lambda t: t.log(),
          "neg": lambda t: -t, "tanh": lambda t: t.tanh()}[op]
    t0 = time.perf_counter()
    for _ in range(reps):
        x.zero_grad()
        fn(x).sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_broadcast_add(m, n, reps):
    """Forward only of ``x + b`` (m, n) + (n,), ms per call.

    The Day 23 C kernel (``broadcast_op``: out[i] = a[i] + b[i % cols]
    in one call) vs the Python path (the row-expansion list in
    ``_broadcast_add`` plus the zip list comp). Forward only, so
    only the add differs between the two sides — the caller toggles
    ``tensor._C_AVAILABLE`` to A/B it in one process. The shapes
    are the bias-add shapes from Day 22's forward profile.
    """
    x = Tensor.randn((m, n), seed=0)
    b = Tensor.randn((n,), seed=1)
    t0 = time.perf_counter()
    for _ in range(reps):
        _ = x + b
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_tensor_gelu(m, n, reps):
    """Forward + backward of one fused ``Tensor.gelu``, ms per call.

    The Day 23 C path (``gelu_fwd`` forward + ``gelu_grads``
    backward, one call each) vs the Python loops. The loss is
    ``gelu(a).sum()`` on purpose: the sum backward has no C kernel,
    so only the GELU differs between the two sides. The caller
    toggles ``tensor._C_AVAILABLE`` to A/B it in one process.
    """
    a = Tensor.randn((m, n), seed=0, requires_grad=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        a.zero_grad()
        a.gelu().sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_layer_norm(m, n, reps):
    """Forward of ``a.layer_norm()`` only, ms per call.

    No grads (``requires_grad=False``), so the graph nodes are
    built but no backward runs — this isolates the forward
    mean/var loops the Day 25 C kernel replaces. The caller
    toggles ``tensor._C_AVAILABLE`` to A/B it in one process.
    """
    a = Tensor.randn((m, n), seed=0)
    t0 = time.perf_counter()
    for _ in range(reps):
        a.layer_norm()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_layer_norm_full(m, n, reps):
    """Forward + backward of ``a.layer_norm().sum()``, ms per call.

    The Day 26 C path (``layer_norm_grads``: the per-row means in
    one call) vs the Python loops in ``layer_norm._bw``. The
    forward is the Day 25 C kernel on both sides, so this is the
    backward ratio, not the op ratio — the loss is
    ``layer_norm(a).sum()`` on purpose (the sum backward has no
    C kernel). The caller toggles ``tensor._C_AVAILABLE`` to A/B
    it in one process.
    """
    a = Tensor.randn((m, n), seed=0, requires_grad=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        a.zero_grad()
        a.layer_norm().sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_softmax_fwd(m, n, reps):
    """Forward of ``a.softmax()`` only, ms per call.

    No grads (``requires_grad=False``), so the graph nodes are
    built but no backward runs — this isolates the forward
    max/exp/sum loops the Day 26 C kernel replaces. The caller
    toggles ``tensor._C_AVAILABLE`` to A/B it in one process.
    """
    a = Tensor.randn((m, n), seed=0)
    t0 = time.perf_counter()
    for _ in range(reps):
        a.softmax()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_softmax(m, n, reps):
    """Forward + backward of ``a.softmax().sum()``, ms per call.

    The Day 25 C path (``softmax_grads``: the Jacobian in one call)
    vs the Python loops in ``softmax._bw``, plus the Day 26 C
    forward (``softmax_fwd``) vs the Python max/exp/sum loops —
    both are C on the C side now, so this is the full-op ratio.
    The loss is ``softmax(a).sum()`` on purpose (the sum backward
    has no C kernel). The caller toggles ``tensor._C_AVAILABLE``
    to A/B it in one process.
    """
    a = Tensor.randn((m, n), seed=0, requires_grad=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        a.zero_grad()
        a.softmax().sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_narrow(m, n, reps):
    """Forward + backward of ``a.narrow(1, 0, n // 2).sum()``, ms per call.

    Day 25 put the backward scatter in C (``narrow_grad``), Day 27
    the forward slice (``narrow_fwd`` + ``_new_raw``) — both
    halves are C now, vs the Python list comp + scatter loops.
    The caller toggles
    ``tensor._C_AVAILABLE`` to A/B it in one process.
    """
    a = Tensor.randn((m, n), seed=0, requires_grad=True)
    half = n // 2
    t0 = time.perf_counter()
    for _ in range(reps):
        a.zero_grad()
        a.narrow(1, 0, half).sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_adam_clip(reps):
    """clip + Adam step + zero_grad over the tiny-LM param shapes,
    ms per step. The caller toggles ``optim._C_AVAILABLE``."""
    import random
    rng = random.Random(0)
    shapes = [(384, 16), (384, 16)] + [(16, 16), (16,)] * 8 + \
        [(64, 16), (64,), (16, 64), (16,)] * 2 + [(16,), (16,)] * 4
    params = []
    for shape in shapes:
        n = 1
        for d in shape:
            n *= d
        p = Tensor([rng.gauss(0, 0.1) for _ in range(n)],
                   shape=shape, requires_grad=True)
        p.grad = Tensor([rng.gauss(0, 0.1) for _ in range(n)],
                        shape=shape)
        params.append(p)
    opt = Adam(params, lr=0.05)
    t0 = time.perf_counter()
    for _ in range(reps):
        clip_grad_norm_(params, 1.0)
        opt.step()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_narrow_fwd(m, n, reps):
    """Forward only of ``a.narrow(1, 0, n // 2)``, ms per call."""
    a = Tensor.randn((m, n), seed=0, requires_grad=True)
    half = n // 2
    t0 = time.perf_counter()
    for _ in range(reps):
        a.narrow(1, 0, half)
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_gelu(m, n, reps):
    """Forward + backward of one fused tape GELU, ms per call.

    The Day 22 C kernel (``gelu_grads``: the analytic derivative in
    one call) vs the Python loop in ``Tape.backward``'s OP_GELU
    branch. The loss is ``gelu(a).sum()`` on purpose: the sum
    backward has no C kernel, so only the GELU backward differs
    between the two sides. The caller toggles
    ``darkcore.C_AVAILABLE`` to A/B it in one process.
    """
    import random
    rng = random.Random(22)
    x_vals = [rng.uniform(-2, 2) for _ in range(m * n)]
    t0 = time.perf_counter()
    for _ in range(reps):
        tape = Tape()
        a = tape.leaf(x_vals, shape=(m, n))
        a.gelu().sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_backward(m, k, n, reps):
    a_data = Tensor.randn((m, k), seed=0).tolist()
    b_data = Tensor.randn((m, k), seed=1).tolist()
    w_data = Tensor.randn((k, n), seed=2).tolist()
    t0 = time.perf_counter()
    for _ in range(reps):
        tape = Tape()
        a = tape.leaf(a_data)
        b = tape.leaf(b_data)
        c = tape.leaf(0.25)
        w = tape.leaf(w_data)
        ((a * b + c).relu() @ w).sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_fused_layer(batch, in_f, out_f, reps):
    """Forward + backward of one fused_linear_relu layer, ms per call.

    The Day 20 C path (one ``matmul_t_grads`` call for both grads)
    vs the Python path (two ``matmul_rows_into`` calls + a
    transpose). The caller toggles ``darkcore.C_AVAILABLE`` to A/B
    them in one process.
    """
    import random
    rng = random.Random(20)
    x_vals = [rng.uniform(-1, 1) for _ in range(batch * in_f)]
    w_vals = [rng.uniform(-0.5, 0.5) for _ in range(out_f * in_f)]
    b_vals = [rng.uniform(-0.5, 0.5) for _ in range(out_f)]
    t0 = time.perf_counter()
    for _ in range(reps):
        tape = Tape()
        x = tape.leaf(x_vals, shape=(batch, in_f))
        w = tape.leaf(w_vals, shape=(out_f, in_f))
        b = tape.leaf(b_vals, shape=(out_f,))
        fused_linear_relu(x, w, b).sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_fused_sgd(sizes, momentum, weight_decay, reps, use_c):
    params = [array("f", [0.5] * n) for n in sizes]
    grads = [array("f", [0.1] * n) for n in sizes]
    state = None
    # Python loop directly, or the dispatcher (C when built, else Python).
    fn = dc.fused_sgd_step if use_c else dc.fused_sgd_step_py
    t0 = time.perf_counter()
    for _ in range(reps):
        state = fn(params, grads, lr=0.05, momentum=momentum,
                   weight_decay=weight_decay, state=state)
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_machinery(reps):
    """Day 31 per-call machinery, ns/call, old form vs new.

    The requires-grad check every ``_new``/``_new_raw`` runs
    (39,447 calls/epoch; the genexpr was the Day 30 forward
    profile's biggest own-time at 0.095s): the pre-Day-31
    ``any(getattr(p, "requires_grad", False) for p in parents)``
    reproduced inline here vs ``tensor._any_requires``. Plus the
    current ``_new_raw`` / ``_from_raw`` construction cost (fresh
    2-element array each call, allocation included) and one
    ``narrow`` forward+backward at the epoch shape (8,16)->(8,4).
    """
    a = Tensor([1.0, 2.0], requires_grad=True)
    b = Tensor([3.0, 4.0])
    bw = lambda: None
    cases = [
        ("requires check, 1 parent",
         lambda: any(getattr(p, "requires_grad", False)
                     for p in (a,)),
         lambda: tensor_mod._any_requires((a,))),
        ("requires check, 2 parents",
         lambda: any(getattr(p, "requires_grad", False)
                     for p in (b, a)),
         lambda: tensor_mod._any_requires((b, a))),
        ("_new_raw (2 elems)", None,
         lambda: a._new_raw(array("f", [1.0, 2.0]), (2,), (a,),
                            "op", bw)),
        ("_from_raw (2 elems)", None,
         lambda: Tensor._from_raw(array("f", [1.0, 2.0]), (2,))),
    ]
    out = []
    for name, old, new in cases:
        row = [name, None, None]
        for i, fn in ((1, old), (2, new)):
            if fn is None:
                continue
            best = None
            for _ in range(5):
                t0 = time.perf_counter()
                for _ in range(reps):
                    fn()
                dt = (time.perf_counter() - t0) / reps * 1e9
                best = dt if best is None else min(best, dt)
            row[i] = best
        out.append(tuple(row))
    x = Tensor.randn((8, 16), seed=1, requires_grad=True)
    best = None
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(reps // 10):
            x.zero_grad()
            x.narrow(1, 4, 4).sum().backward()
        dt = (time.perf_counter() - t0) / (reps // 10) * 1e9
        best = dt if best is None else min(best, dt)
    out.append(("narrow (8,16)->(8,4) fwd+bw", None, best))
    return out


def _time_getitem(m, n, reps):
    """Forward + backward of ``a[3].sum()``, ms per call (Day 32).

    The row backward is the existing C narrow scatter
    (dim=0, length=1) vs the Python loop over cols — the
    CrossEntropyLoss row gather, 804 calls/epoch at (8, 384).
    The caller toggles ``tensor._C_AVAILABLE``.
    """
    a = Tensor.randn((m, n), seed=0, requires_grad=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        a.zero_grad()
        a[3].sum().backward()
    return (time.perf_counter() - t0) / reps * 1000.0


def _time_walk(reps):
    """Backward topo walk, us/call, Day 32 old vs new (243 nodes).

    Old: (node, done) marker tuples + id() visited set +
    reversed() parent iterator, reproduced inline. New: bare-node
    stack with an expanded set, Tensor-identity sets, arity-direct
    parent pushes — the algorithm now in Tensor.backward,
    reproduced here so both sides run in one process. The topo
    orders are asserted identical before timing.
    """
    x = Tensor.randn((8, 16), seed=1, requires_grad=True)
    w = Tensor.randn((16, 16), seed=2, requires_grad=True)
    y = x
    for _ in range(60):
        y = (y.matmul_t(w)).relu() + y * 0.1
    root = y.sum()

    def walk_old():
        topo = []
        visited = set()
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if done:
                topo.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            if not node.requires_grad:
                continue
            stack.append((node, True))
            for p in reversed(node._prev):
                stack.append((p, False))
        return topo

    def walk_new():
        topo = []
        visited = set()
        expanded = set()
        stack = [root]
        push = stack.append
        pop = stack.pop
        topo_append = topo.append
        while stack:
            node = pop()
            if node in expanded:
                expanded.discard(node)
                topo_append(node)
                continue
            if node in visited:
                continue
            visited.add(node)
            if not node.requires_grad:
                continue
            expanded.add(node)
            push(node)
            prev = node._prev
            if len(prev) == 1:
                push(prev[0])
            elif len(prev) == 2:
                push(prev[1])
                push(prev[0])
            elif prev:
                for p in reversed(prev):
                    push(p)
        return topo

    assert [id(n) for n in walk_old()] == [id(n) for n in walk_new()]
    out = []
    for fn in (walk_old, walk_new):
        best = None
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            dt = (time.perf_counter() - t0) / reps * 1e6
            best = dt if best is None else min(best, dt)
        out.append(best)
    return len(walk_new()), out[0], out[1]


def main():
    print("tape backward ((a*b + c).relu() @ W).sum():")
    print(f"  {'shape':>18} {'ms/step':>9} {'vs baseline':>12}")
    for (m, k, n), reps in [((8, 16, 8), 100), ((32, 32, 32), 50)]:
        ms = _time_backward(m, k, n, reps)
        base = BASELINE_BACKWARD[(m, k, n)]
        print(f"  ({m},{k})@({k},{n}): {ms:>9.2f} "
              f"{base / ms:>11.2f}x")

    # One fused linear+ReLU layer: the C grads (one matmul_t_grads
    # call) vs the Python path (two matmul_rows_into calls + a
    # transpose), same process, same shapes as the deep-MLP
    # profiler's isolated layer (64, 16) -> (64, 16).
    print("\none fused linear+ReLU layer (ms/call, C grads vs Python):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (batch, in_f, out_f), reps in [((64, 16, 16), 50),
                                       ((8, 64, 16), 100)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_fused_layer(batch, in_f, out_f, reps)
            print(f"  ({batch},{in_f})->({out_f}): {ms_py:>9.2f} "
                  f"(Python only)")
            continue
        ms_c = _time_fused_layer(batch, in_f, out_f, reps)
        dc.C_AVAILABLE = False  # force the Python backward
        try:
            ms_py = _time_fused_layer(batch, in_f, out_f, reps)
        finally:
            dc.C_AVAILABLE = True
        print(f"  ({batch},{in_f})->({out_f}): {ms_c:>9.2f} {ms_py:>9.2f} "
              f"{ms_py / ms_c:>7.2f}x")

    # Param sizes of a tiny GPT-ish model: embedding + blocks + head.
    sizes = [384 * 16, 16 * 16, 16 * 64, 64 * 16, 16 * 384, 384]
    total = sum(sizes)
    print(f"\nfused_sgd_step over {total} params "
          f"({len(sizes)} tensors):")
    for momentum, wd in [(0.0, 0.0), (0.9, 0.01)]:
        ms = _time_fused_sgd(sizes, momentum, wd, reps=200, use_c=False)
        print(f"  momentum={momentum} wd={wd}: {ms:.3f} ms/step "
              f"(Python)")
        if hasattr(dc, "fused_sgd_step_c"):
            ms_c = _time_fused_sgd(sizes, momentum, wd, reps=200,
                                   use_c=True)
            print(f"  momentum={momentum} wd={wd}: {ms_c:.3f} ms/step "
                  f"(C)  {ms / ms_c:.1f}x")

    # matmul_t forward+backward: C grads vs the Python loops, same
    # process, same shapes as Day 15's per-call table.
    print("\nmatmul_t forward+backward (ms/call, C grads vs Python loops):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, k, n), reps in [((8, 16, 16), 50), ((8, 16, 384), 20),
                            ((8, 64, 16), 20)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_matmul_t(m, k, n, reps)
            print(f"  ({m},{k})@({n},{k}).T: {ms_py:>9.2f} (Python only)")
            continue
        ms_c = _time_matmul_t(m, k, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python loops
        try:
            ms_py = _time_matmul_t(m, k, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{k})@({n},{k}).T: {ms_c:>9.2f} {ms_py:>9.2f} "
              f"{ms_py / ms_c:>7.2f}x")

    # matmul_t forward only: C forward vs the Python triple loop.
    print("\nmatmul_t forward only (ms/call, C vs Python loops):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, k, n), reps in [((8, 16, 16), 200), ((8, 16, 384), 50),
                            ((8, 64, 16), 100)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_matmul_t_fwd(m, k, n, reps)
            print(f"  ({m},{k})@({n},{k}).T: {ms_py:>9.2f} (Python only)")
            continue
        ms_c = _time_matmul_t_fwd(m, k, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python loops
        try:
            ms_py = _time_matmul_t_fwd(m, k, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{k})@({n},{k}).T: {ms_c:>9.2f} {ms_py:>9.2f} "
              f"{ms_py / ms_c:>7.2f}x")

    # Plain matmul forward+backward: C forward + grads vs the
    # Python triple loops, same toggle. The shapes are the two
    # attention sites: SDPA's weights @ v (8,8)@(8,16) and the
    # MHA out-projection head @ W-block (8,16)@(16,16), plus the
    # (8,16)@(16,384) head projection width.
    print("\nplain matmul forward+backward (ms/call, C vs Python loops):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, k, n), reps in [((8, 8, 16), 50), ((8, 16, 16), 50),
                            ((8, 16, 384), 20)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_matmul(m, k, n, reps)
            print(f"  ({m},{k})@({k},{n}): {ms_py:>9.2f} (Python only)")
            continue
        ms_c = _time_matmul(m, k, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python loops
        try:
            ms_py = _time_matmul(m, k, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{k})@({k},{n}): {ms_c:>9.2f} {ms_py:>9.2f} "
              f"{ms_py / ms_c:>7.2f}x")

    # Plain matmul forward only: C forward vs the Python triple loop.
    print("\nplain matmul forward only (ms/call, C vs Python loops):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, k, n), reps in [((8, 8, 16), 200), ((8, 16, 16), 200),
                            ((8, 16, 384), 50)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_matmul_fwd(m, k, n, reps)
            print(f"  ({m},{k})@({k},{n}): {ms_py:>9.2f} (Python only)")
            continue
        ms_c = _time_matmul_fwd(m, k, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python loops
        try:
            ms_py = _time_matmul_fwd(m, k, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{k})@({k},{n}): {ms_c:>9.2f} {ms_py:>9.2f} "
              f"{ms_py / ms_c:>7.2f}x")

    # Elementwise mul forward+backward: C grads vs the Python list
    # comps. The (8, 64) shape is the GELU width in the tiny-LM
    # epoch, whose __mul__._bw the Day 18 profile made the top sink
    # (1.80s own over 3,216 calls).
    print("\nelementwise mul forward+backward (ms/call, C vs Python):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 64), 100), ((32, 32), 100),
                         ((64, 64), 50)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_mul(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.2f} (Python only)")
            continue
        ms_c = _time_mul(m, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python list comps
        try:
            ms_py = _time_mul(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.2f} {ms_py:>9.2f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\\nbroadcast mul (m, n) * (n,) forward+backward (ms/call, C vs Python):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 16), 200), ((8, 64), 200),
                         ((8, 384), 100)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_mul_broadcast(m, n, reps)
            print(f"  ({m},{n})*(n,): {ms_py:>9.2f} (Python only)")
            continue
        ms_c = _time_mul_broadcast(m, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python list comps
        try:
            ms_py = _time_mul_broadcast(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n})*(n,): {ms_c:>9.2f} {ms_py:>9.2f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nTensor._accum (ms/call, C vs Python += loop):")
    print(f"  {'n':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for n, reps in [(512, 200), (4096, 50), (16384, 20)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_accum(n, reps)
            print(f"  {n:>18}: {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_accum(n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python loop
        try:
            ms_py = _time_accum(n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  {n:>18}: {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nbroadcast row-reduce (x + b).sum() (ms/call, C vs Python):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 16), 200), ((8, 64), 200),
                         ((8, 384), 100)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_reduce_rows(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_reduce_rows(m, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python loop
        try:
            ms_py = _time_reduce_rows(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nscalar mul forward+backward (x * 0.5).sum() "
          "(ms/call, C vs Python):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 64), 100), ((32, 32), 100),
                         ((64, 64), 50)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_scalar_mul(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_scalar_mul(m, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python list comp
        try:
            ms_py = _time_scalar_mul(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nbroadcast add forward only (x + b) (ms/call, C vs Python):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 16), 200), ((8, 64), 200),
                         ((8, 384), 100)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_broadcast_add(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_broadcast_add(m, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python lists
        try:
            ms_py = _time_broadcast_add(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nzero-d sub forward+backward (x - s) (ms/call, C vs Python):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for n, reps in [(16, 200), (64, 200), (384, 100)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_zero_d(n, reps)
            print(f"  ({n},): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_zero_d(n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python lists
        try:
            ms_py = _time_zero_d(n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({n},): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nunary exp/log/neg/tanh forward+backward (ms/call, C vs Python):")
    print(f"  {'op':>6} {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for op in ("exp", "log", "neg", "tanh"):
        for (m, n), reps in [((8, 16), 200), ((8, 64), 200),
                             ((8, 384), 100)]:
            if not dc.C_AVAILABLE:
                print("  C core not built — Python numbers only")
                ms_py = _time_unary(op, m, n, reps)
                print(f"  {op:>6} ({m},{n}): {ms_py:>9.3f} (Python only)")
                continue
            ms_c = _time_unary(op, m, n, reps)
            tensor_mod._C_AVAILABLE = False  # force the Python lists
            try:
                ms_py = _time_unary(op, m, n, reps)
            finally:
                tensor_mod._C_AVAILABLE = True
            print(f"  {op:>6} ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
                  f"{ms_py / ms_c:>7.2f}x")
    print("\nfused Tensor GELU forward+backward (ms/call, C vs Python):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 16), 200), ((8, 64), 100),
                         ((64, 64), 50)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_tensor_gelu(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_tensor_gelu(m, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python loops
        try:
            ms_py = _time_tensor_gelu(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nfused tape GELU forward+backward (ms/call, C vs Python):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 16), 200), ((8, 64), 100),
                         ((64, 64), 50)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_gelu(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_gelu(m, n, reps)
        dc.C_AVAILABLE = False  # force the Python GELU backward
        try:
            ms_py = _time_gelu(m, n, reps)
        finally:
            dc.C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nLayerNorm forward only (ms/call, C vs Python loops):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 16), 200), ((8, 64), 100),
                         ((8, 384), 50)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_layer_norm(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_layer_norm(m, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python loops
        try:
            ms_py = _time_layer_norm(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nLayerNorm forward+backward (ms/call, C grads vs Python):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 16), 200), ((8, 64), 100),
                         ((8, 384), 50)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_layer_norm_full(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_layer_norm_full(m, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python loops
        try:
            ms_py = _time_layer_norm_full(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nsoftmax forward only (ms/call, C vs Python loops):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 16), 200), ((8, 64), 100),
                         ((8, 384), 50)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_softmax_fwd(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_softmax_fwd(m, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python loops
        try:
            ms_py = _time_softmax_fwd(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nsoftmax forward+backward (ms/call, C grads vs Python):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 16), 200), ((8, 64), 100),
                         ((8, 384), 50)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_softmax(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_softmax(m, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python loops
        try:
            ms_py = _time_softmax(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nnarrow forward+backward (ms/call, C vs Python):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 16), 200), ((8, 64), 100),
                         ((8, 384), 50)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_narrow(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_narrow(m, n, reps)
        tensor_mod._C_AVAILABLE = False  # force the Python loops
        try:
            ms_py = _time_narrow(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nnarrow forward only (ms/call, C vs Python list comp):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 16), 2000), ((16, 16), 2000),
                         ((8, 384), 500)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_narrow_fwd(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_narrow_fwd(m, n, reps)
        tensor_mod._C_AVAILABLE = False
        try:
            ms_py = _time_narrow_fwd(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    print("\nclip + Adam step over the tiny-LM params "
          "(ms/step, C vs Python loops):")
    if not dc.C_AVAILABLE:
        print("  C core not built — Python numbers only")
        print(f"  {_time_adam_clip(51):>9.3f} (Python only)")
    else:
        ms_c = _time_adam_clip(51)
        optim_mod._C_AVAILABLE = False
        try:
            ms_py = _time_adam_clip(51)
        finally:
            optim_mod._C_AVAILABLE = True
        print(f"  C {ms_c:.3f}  Python {ms_py:.3f}  "
              f"{ms_py / ms_c:.2f}x")
    print("\nper-call machinery (ns/call, Day 31 old vs new):")
    print(f"  {'case':>34} {'old':>9} {'new':>9} {'speedup':>8}")
    for name, ns_old, ns_new in _time_machinery(50000):
        if ns_old is None:
            print(f"  {name:>34} {'-':>9} {ns_new:>9.0f} {'-':>8}")
        else:
            print(f"  {name:>34} {ns_old:>9.0f} {ns_new:>9.0f} "
                  f"{ns_old / ns_new:>7.2f}x")
    print("\ngetitem row forward+backward a[3].sum() "
          "(ms/call, C scatter vs Python loop):")
    print(f"  {'shape':>18} {'C':>9} {'Python':>9} {'speedup':>8}")
    for (m, n), reps in [((8, 16), 2000), ((8, 64), 2000),
                         ((8, 384), 1000)]:
        if not dc.C_AVAILABLE:
            print("  C core not built — Python numbers only")
            ms_py = _time_getitem(m, n, reps)
            print(f"  ({m},{n}): {ms_py:>9.3f} (Python only)")
            continue
        ms_c = _time_getitem(m, n, reps)
        tensor_mod._C_AVAILABLE = False
        try:
            ms_py = _time_getitem(m, n, reps)
        finally:
            tensor_mod._C_AVAILABLE = True
        print(f"  ({m},{n}): {ms_c:>9.3f} {ms_py:>9.3f} "
              f"{ms_py / ms_c:>7.2f}x")
    nodes, us_old, us_new = _time_walk(3000)
    print(f"\nbackward topo walk ({nodes} nodes, us/call, "
          f"Day 32 old vs new):")
    print(f"  old {us_old:.1f}  new {us_new:.1f}  "
          f"{us_old / us_new:.2f}x")
    print("OK — backward benchmark complete.")


if __name__ == "__main__":
    main()
