"""darklearn.darkcore — DarkCore, darklearn's own engine.

This is the engine the user asked for: our own design, not a copy of
PyTorch / micrograd / tutorial code. The *maths* is universal and cannot
change (matmul is matmul, the chain rule is the chain rule, SGD is SGD) —
what is ours is *how the engine is built*:

1. **Tiled matmul** (``matmul_tiled``): block 32, loop order i-k-j, locals
   cached outside the inner loop, no attribute lookups inside it.
   Honest note (measured, see ``examples/bench_darkcore.py``): in CPython
   tiling alone is only ~1.15x faster than the naive i-j-k loop, because
   the bottleneck is Python bytecode, not cache. So the *fast* Python path
   is ``matmul_rows``: B is transposed once into contiguous rows and each
   dot product runs in C via ``sum(map(mul, ...))`` (~4x). The tiled
   kernel stays as the reference kernel and as the C kernel's layout.
2. **Fused linear**: ``fused_linear_relu`` does matmul + bias + ReLU in
   one pass over x/W — no intermediate (batch, out) tensors at all.
3. **Tape autograd**: no per-op closures, no recursive DFS. A ``Tape``
   holds a flat list of values and a flat list of records
   ``(op_code, out_idx, in_idx_tuple, saved)`` where op codes are small
   ints (1=ADD, 2=MUL, 3=MATMUL, 4=RELU, 5=SUM, 6=FUSED_LINEAR_RELU,
   7=SUB, 8=DIV, 9=GATHER, 10=SOFTMAX, 11=LAYERNORM, 12=TANH,
   13=TRANSPOSE, 14=GELU).
   ``backward()`` is a single iterative loop over the tape in reverse.
4. **Buffer pool**: ``BufferPool`` recycles scratch ``array('f')``
   buffers (transposes and matmul temporaries in backward, plus the
   small grad temporaries of add/mul/relu/sum/fused-linear backward —
   broadcast expansions, elementwise products, reductions — all
   acquired from the pool and released right after the grad is
   accumulated, since accumulation copies). Live outputs are never
   pooled — only scratch that is released after use.
5. **Fused optimizer step**: ``fused_sgd_step`` updates params in place
   in one pass per tensor (grad + weight decay + momentum + step fused,
   no per-param Python objects).

Optional C core: if ``darklearn/_darkcore*.so`` was built (see
``scripts/build_c.py``), ``matmul`` / fused ops dispatch to C; otherwise
they fall back to the pure-Python kernels above. Installing darklearn
never requires C.

``tensor.py`` is untouched and keeps working — DarkCore runs in parallel
to it, and the tests compare the two engines against each other.
"""

from __future__ import annotations

import math
import random
from array import array
from operator import mul

# -- op codes (ints, not strings, not closures) -------------------------------
OP_NONE = 0
OP_ADD = 1
OP_MUL = 2
OP_MATMUL = 3
OP_RELU = 4
OP_SUM = 5
OP_FUSED_LINEAR_RELU = 6
OP_SUB = 7
OP_DIV = 8
OP_GATHER = 9
OP_SOFTMAX = 10
OP_LAYERNORM = 11
OP_TANH = 12
OP_TRANSPOSE = 13
OP_GELU = 14

OP_NAMES = {0: "none", 1: "add", 2: "mul", 3: "matmul", 4: "relu",
            5: "sum", 6: "fused_linear_relu", 7: "sub", 8: "div",
            9: "gather", 10: "softmax", 11: "layernorm", 12: "tanh",
            13: "transpose", 14: "gelu"}

# Exact-tanh GELU constants (same as nn.GELU): g(x) =
# 0.5*x*(1+tanh(c*(x+a*x^3))).
_GELU_A = 0.044715
_GELU_C = math.sqrt(2.0 / math.pi)

DEFAULT_BLOCK = 32

# -- optional C core ----------------------------------------------------------
try:  # never fatal: pure Python is always the fallback
    from . import _darkcore as _C
    C_AVAILABLE = True
except Exception:  # ImportError, missing .so, ABI mismatch, ...
    _C = None
    C_AVAILABLE = False


def c_available() -> bool:
    """True when the compiled C core is importable."""
    return C_AVAILABLE


# -- small helpers ------------------------------------------------------------

def _numel(shape) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def _flatten(data):
    """Flatten nested lists / scalars / array('f') -> (flat_list, shape|None)."""
    if isinstance(data, (int, float)):
        return [float(data)], ()
    if isinstance(data, array):
        return [float(x) for x in data], None
    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            return [], (0,)
        if isinstance(data[0], (list, tuple)):
            inner, _ = _flatten(data[0])
            cols = len(inner)
            flat: list[float] = []
            for row in data:
                f, _ = _flatten(row)
                flat.extend(f)
            return flat, (len(data), cols)
        return [float(x) for x in data], (len(data),)
    raise TypeError(f"cannot build CoreTensor from {type(data)}")


def _transpose_into(data, rows: int, cols: int, out) -> None:
    """out[c*rows + r] = data[r*cols + c] — plain loops, no allocation."""
    for r in range(rows):
        base = r * cols
        for c in range(cols):
            out[c * rows + r] = data[base + c]


# -- buffer pool ---------------------------------------------------------------

class BufferPool:
    """Recycle scratch ``array('f')`` buffers by size.

    Only scratch is pooled: transposes and matmul temporaries created
    inside backward / fused ops, released right after use. Live outputs
    are never handed out from the pool. ``stats()`` reports reuse so the
    benefit is measurable, not assumed.
    """

    def __init__(self, max_per_size: int = 4):
        self._bins: dict[int, list] = {}
        self._max = max_per_size
        self.acquired = 0
        self.reused = 0

    def acquire(self, n: int):
        """Return a zeroed ``array('f')`` of length n (recycled if possible)."""
        b = self._bins.get(n)
        if b:
            self.reused += 1
            buf = b.pop()
            for i in range(n):
                buf[i] = 0.0
            return buf
        self.acquired += 1
        return array("f", bytes(4 * n))

    def acquire_dirty(self, n: int):
        """Return an ``array('f')`` of length n, contents undefined.

        Same recycling as ``acquire`` but without the zeroing pass —
        for callers that overwrite every element before reading it
        (a matmul output, an elementwise product, a masked grad).
        The zeroing loop is pure overhead for those callers: measured
        ~88 us at n=1024 on this VM, nearly as much as the fill itself.
        Never use for a buffer that is accumulated into (+=) or only
        partly written.
        """
        b = self._bins.get(n)
        if b:
            self.reused += 1
            return b.pop()
        self.acquired += 1
        return array("f", bytes(4 * n))

    def release(self, buf) -> None:
        """Return a scratch buffer to the pool (dropped when the bin is full)."""
        b = self._bins.setdefault(len(buf), [])
        if len(b) < self._max:
            b.append(buf)

    def stats(self) -> dict:
        return {"acquired": self.acquired, "reused": self.reused,
                "cached": sum(len(v) for v in self._bins.values())}


_POOL = BufferPool()


# -- raw matmul kernels (operate on flat array('f'), no Tensor objects) -------

def matmul_tiled(a, b, m: int, k: int, n: int, block: int = DEFAULT_BLOCK):
    """Tiled matmul, block size ``block``, loop order i-k-j.

    ``a`` is (m, k), ``b`` is (k, n), both flat row-major ``array('f')``.
    Returns a fresh ``array('f')`` of shape (m, n). All loop bounds are
    locals; the inner loop touches one row of ``a`` (one scalar ``aik``),
    one row of ``b`` and one row of the output — the tiling keeps those
    rows hot. See the module docstring for why this alone is ~1.15x in
    CPython, and why ``matmul_rows`` is the fast Python path.
    """
    out = array("f", bytes(4 * m * n))
    ad, bd, od = a, b, out
    B = block
    for ii in range(0, m, B):
        i_end = ii + B if ii + B < m else m
        for kk in range(0, k, B):
            k_end = kk + B if kk + B < k else k
            for jj in range(0, n, B):
                j_end = jj + B if jj + B < n else n
                for i in range(ii, i_end):
                    a_row = i * k
                    o_row = i * n
                    for k2 in range(kk, k_end):
                        aik = ad[a_row + k2]
                        b_row = k2 * n
                        for j in range(jj, j_end):
                            od[o_row + j] += aik * bd[b_row + j]
    return out


def matmul_tiled_into(a, b, m: int, k: int, n: int, out, block: int = DEFAULT_BLOCK) -> None:
    """Tiled matmul writing into ``out`` (a pooled scratch buffer).

    ``out`` is zeroed first, because pooled buffers may hold stale data.
    """
    for i in range(m * n):
        out[i] = 0.0
    ad, bd, od = a, b, out
    B = block
    for ii in range(0, m, B):
        i_end = ii + B if ii + B < m else m
        for kk in range(0, k, B):
            k_end = kk + B if kk + B < k else k
            for jj in range(0, n, B):
                j_end = jj + B if jj + B < n else n
                for i in range(ii, i_end):
                    a_row = i * k
                    o_row = i * n
                    for k2 in range(kk, k_end):
                        aik = ad[a_row + k2]
                        b_row = k2 * n
                        for j in range(jj, j_end):
                            od[o_row + j] += aik * bd[b_row + j]


def matmul_rows(a, b, m: int, k: int, n: int):
    """Fast pure-Python matmul: transpose B once, dot in C.

    ``B`` is transposed once into a list of contiguous rows (one per
    output column). Each output element is then a dot product of two
    contiguous rows, computed by ``sum(map(mul, ...))`` — the multiply
    and the accumulation both run in C, which is what makes this ~4x
    faster than a Python triple loop. Summation order is k = 0..n-1,
    the same as the naive loop, so results match it bit-for-bit.
    Returns a fresh ``array('f')`` of shape (m, n).
    """
    out = array("f", bytes(4 * m * n))
    matmul_rows_into(a, b, m, k, n, out)
    return out


def matmul_rows_into(a, b, m: int, k: int, n: int, out) -> None:
    """``matmul_rows`` writing into ``out`` (fully overwritten)."""
    a_rows = [list(a[i * k:(i + 1) * k]) for i in range(m)]
    b_cols = [[b[r * n + j] for r in range(k)] for j in range(n)]
    for i in range(m):
        ai = a_rows[i]
        o_row = i * n
        for j in range(n):
            out[o_row + j] = sum(map(mul, ai, b_cols[j]))


def matmul_c(a, b, m: int, k: int, n: int, block: int = DEFAULT_BLOCK):
    """Tiled matmul via the compiled C core. Raises if C is unavailable."""
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use matmul_tiled / matmul_rows instead")
    raw = _C.matmul(a, b, m, k, n, block)
    out = array("f")
    out.frombytes(raw)
    return out


def matmul_t_c(a, b, m: int, k: int, n: int):
    """``A @ B.T`` via the C core: ``a`` is (m, k), ``b`` is (n, k).

    Returns a fresh ``array('f')`` of shape (m, n) — the forward of
    ``Tensor.matmul_t`` with no transposed copy built. Double
    accumulation in k order, the same order as the Python loops in
    ``Tensor.matmul_t``, so results match them to float32 rounding.
    Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python matmul_t instead")
    raw = _C.matmul_t(a, b, m, k, n)
    out = array("f")
    out.frombytes(raw)
    return out


def matmul_fwd_c(a, b, m: int, k: int, n: int):
    """``A @ B`` via the C core: ``a`` is (m, k), ``b`` is (k, n).

    Returns a fresh ``array('f')`` of shape (m, n) — the forward of
    ``Tensor.__matmul__``. Double accumulation in k order, the same
    order as the Python loops in ``Tensor.__matmul__``, so results
    match them to float32 rounding (the tiled ``matmul`` kernel
    accumulates in float32 and drifts ~1e-3 at n=128 — too coarse
    for this forward). Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python matmul instead")
    raw = _C.matmul_fwd(a, b, m, k, n)
    out = array("f")
    out.frombytes(raw)
    return out


def matmul_grads_c(g, a, b, m: int, k: int, n: int):
    """Both matmul grads for ``C = A @ B`` via the C core.

    ``g`` is the upstream grad (m, n), ``a`` is (m, k), ``b`` is
    (k, n). Returns ``(grad_a, grad_b)`` as ``array('f')``:
    ``grad_a = g @ b.T`` (m, k), ``grad_b = a.T @ g`` (k, n). One
    Python->C crossing per backward record, accumulated in double
    and stored as float32 — matches ``matmul_rows_into`` to float32
    rounding. Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python tape backward instead")
    raw_ga, raw_gb = _C.matmul_grads(g, a, b, m, k, n)
    ga = array("f")
    ga.frombytes(raw_ga)
    gb = array("f")
    gb.frombytes(raw_gb)
    return ga, gb


def matmul_t_grads_c(g, a, b, m: int, k: int, n: int):
    """Both matmul grads for ``C = A @ B.T`` via the C core.

    ``g`` is the upstream grad (m, n), ``a`` is (m, k), ``b`` is
    (n, k). Returns ``(grad_a, grad_b)`` as ``array('f')``:
    ``grad_a = g @ b`` (m, k), ``grad_b = g.T @ a`` (n, k). One
    Python->C crossing per backward record, accumulated in double
    and stored as float32 — matches ``Tensor.matmul_t._bw``'s
    Python loops bit-for-bit. Day 26: the two grads are accumulated
    in one fused i, j, k2 pass over double buffers (one read of G
    per (i, j), both operands row-sequential) instead of two
    strided passes — the per-element summation order is unchanged,
    so the results are bit-identical to the two-pass kernel.
    Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python matmul_t backward instead")
    raw_ga, raw_gb = _C.matmul_t_grads(g, a, b, m, k, n)
    ga = array("f")
    ga.frombytes(raw_ga)
    gb = array("f")
    gb.frombytes(raw_gb)
    return ga, gb


def mul_grads_c(g, a, b, n: int):
    """Both elementwise-mul grads for ``C = A * B`` via the C core.

    ``g`` is the upstream grad, ``a`` and ``b`` the two operands —
    all three the same shape, ``n`` elements, flat row-major.
    Returns ``(grad_a, grad_b)`` as ``array('f')``:
    ``grad_a = g * b``, ``grad_b = g * a``. One Python->C crossing
    for both grads, computed in double and stored as float32 —
    matches ``Tensor.__mul__._bw``'s Python list comps to float32
    rounding. Raises if C is unavailable. The broadcast cases keep
    the Python path (the caller only uses this kernel when both
    operands have the same shape as the output).
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python mul backward instead")
    raw_ga, raw_gb = _C.mul_grads(g, a, b, n)
    ga = array("f")
    ga.frombytes(raw_ga)
    gb = array("f")
    gb.frombytes(raw_gb)
    return ga, gb


def mul_grads_broadcast_c(g, a, b, rows: int, cols: int):
    """Both elementwise-mul grads for ``C = A * B`` via the C core,
    where ``A`` is (rows, cols) and ``B`` is (cols,) — the LayerNorm
    gamma broadcast.

    ``g`` is the upstream grad, ``a`` and ``b`` the two operands,
    all flat row-major. Returns ``(grad_a, grad_b)`` as
    ``array('f')``: ``grad_a`` is (rows, cols),
    ``grad_a[i] = g[i] * b[i % cols]``; ``grad_b`` is (cols,),
    ``grad_b[j] = sum_r g[r*cols+j] * a[r*cols+j]`` accumulated in
    row order. One Python->C crossing for both grads. ``grad_b``
    rounds each product to float32 BEFORE the double sum, because
    that is what ``Tensor.__mul__._bw``'s Python path does: it
    stores the products in an ``array('f')`` and only then sums
    them in ``_reduce_grad``. (Day 24's first draft summed the
    double products and stored once — that differs by ~1 ulp on
    the gamma grads, and the Day 25 probe showed that 1 ulp flips
    the tiny-LM trajectory, so the kernel now matches the Python
    rounding exactly.) ``grad_a`` is one product per element, the
    same in both paths. Raises if C is unavailable. The caller only
    uses this kernel for the (m, n) * (n,) broadcast; the reversed
    (n,) * (m, n) orientation keeps the Python path.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python mul backward instead")
    raw_ga, raw_gb = _C.mul_grads_broadcast(g, a, b, rows, cols)
    ga = array("f")
    ga.frombytes(raw_ga)
    gb = array("f")
    gb.frombytes(raw_gb)
    return ga, gb


def gelu_grads_c(g, x, t, n: int):
    """The exact-tanh GELU grad via the C core.

    ``g`` is the upstream grad, ``x`` the live input, ``t`` the
    tanh(u) values saved by forward — all three flat row-major,
    ``n`` elements. Returns an ``array('f')``:
    ``grad = g * (0.5*(1+t) + 0.5*x*(1-t^2)*c*(1+3*a*x^2))``
    with ``c = sqrt(2/pi)`` and ``a = 0.044715`` — the same
    constants (``_GELU_C`` / ``_GELU_A``) as ``nn.GELU`` and the
    Python loop in ``Tape.backward``'s OP_GELU branch. One
    Python->C crossing, computed in double and stored as float32 —
    matches that Python loop to float32 rounding. Raises if C is
    unavailable. The caller only uses this kernel for the fused
    GELU record (the composed GELU has no single saved tanh).
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python GELU backward instead")
    raw = _C.gelu_grads(g, x, t, n, _GELU_C, _GELU_A)
    out = array("f")
    out.frombytes(raw)
    return out


def gelu_fwd_c(x, n: int):
    """The exact-tanh GELU forward via the C core.

    ``x`` is the flat row-major input, ``n`` elements. Returns
    ``(out, t)`` as ``array('f')``: ``t = tanh(c*(x + a*x^3))`` and
    ``out = 0.5*x*(1+t)`` with ``c = sqrt(2/pi)`` and ``a =
    0.044715`` — the same constants (``_GELU_C`` / ``_GELU_A``) as
    ``nn.GELU`` and the Python loop in ``Tensor.gelu``. One
    Python->C crossing, computed in double and stored as float32 —
    matches that Python loop to float32 rounding. Both arrays are
    returned because backward needs the saved ``t`` (see
    ``gelu_grads_c``). Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python GELU forward instead")
    raw_out, raw_t = _C.gelu_fwd(x, n, _GELU_C, _GELU_A)
    out = array("f")
    out.frombytes(raw_out)
    t = array("f")
    t.frombytes(raw_t)
    return out, t


def layer_norm_fwd_c(x, rows: int, cols: int, eps: float = 1e-5):
    """Per-row LayerNorm forward via the C core.

    ``x`` is the flat row-major input, ``rows * cols`` elements.
    Returns ``(out, x_hat, inv_std)`` as ``array('f')``: ``out``
    and ``x_hat`` are the same normalised values in two separate
    buffers (backward reads the saved ``x_hat``), ``inv_std`` is
    the per-row ``1 / sqrt(var + eps)``. One Python->C crossing,
    each row's mean and variance accumulated in double in element
    order and stored as float32 — matches the Python loops in
    ``Tensor.layer_norm`` to float32 rounding. The 1-d case is
    ``rows=1, cols=numel``. Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python layer_norm instead")
    raw_out, raw_xh, raw_inv = _C.layer_norm_fwd(x, rows, cols, eps)
    out = array("f")
    out.frombytes(raw_out)
    x_hat = array("f")
    x_hat.frombytes(raw_xh)
    inv_std = array("f")
    inv_std.frombytes(raw_inv)
    return out, x_hat, inv_std


def layer_norm_grads_c(g, x_hat, inv_std, rows: int, cols: int):
    """The LayerNorm grad via the C core.

    ``g`` is the upstream grad, ``x_hat`` the saved normalised
    values — both flat row-major, ``rows * cols`` elements — and
    ``inv_std`` the per-row ``1 / sqrt(var + eps)`` (``rows``
    elements). Returns an ``array('f')``:
    ``dx = inv * (dy - mean(dy) - x_hat * mean(dy * x_hat))`` per
    row — the same formula as ``Tensor.layer_norm._bw``. One
    Python->C crossing, each row's two means accumulated in double
    in element order and stored as float32 — matches the Python
    loops to float32 rounding. The 1-d case is ``rows=1,
    cols=numel``. Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python layer_norm backward "
                           "instead")
    raw = _C.layer_norm_grads(g, x_hat, inv_std, rows, cols)
    out = array("f")
    out.frombytes(raw)
    return out


def softmax_grads_c(g, s, rows: int, cols: int, dim: int):
    """The softmax grad via the C core.

    ``g`` is the upstream grad, ``s`` the softmax output — both
    flat row-major, ``rows * cols`` elements. Returns an
    ``array('f')``: ``grad_i = s_i * (g_i - sum_j g_j * s_j)``
    per slice, with ``dim`` 1 for row-wise slices (each row of
    length ``cols``) or 0 for column-wise slices (each column of
    length ``rows``); the 1-d case is ``rows=1, cols=numel,
    dim=1``. One Python->C crossing, each slice's dot product
    accumulated in double in slice order and stored as float32 —
    matches the Python loops in ``Tensor.softmax._bw`` to float32
    rounding. Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python softmax backward "
                           "instead")
    if dim not in (0, 1):
        raise ValueError(f"softmax grad dim must be 0 or 1, got {dim}")
    raw = _C.softmax_grads(g, s, rows, cols, dim)
    out = array("f")
    out.frombytes(raw)
    return out


def softmax_fwd_c(x, rows: int, cols: int, dim: int):
    """The softmax forward via the C core.

    ``x`` is the flat row-major input, ``rows * cols`` elements.
    Returns an ``array('f')``: ``out_i = exp(x_i - m) /
    sum_j exp(x_j - m)`` per slice, with ``m`` the slice max and
    ``dim`` 1 for row-wise slices (each row of length ``cols``)
    or 0 for column-wise slices (each column of length ``rows``);
    the 1-d case is ``rows=1, cols=numel, dim=1``. One
    Python->C crossing, each slice's total accumulated in double
    in slice order and stored as float32 — matches the Python
    loops in ``Tensor.softmax`` to float32 rounding. Raises if C
    is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python softmax instead")
    if dim not in (0, 1):
        raise ValueError(f"softmax forward dim must be 0 or 1, got {dim}")
    raw = _C.softmax_fwd(x, rows, cols, dim)
    out = array("f")
    out.frombytes(raw)
    return out


def narrow_grad_c(g, rows: int, cols: int, dim: int, start: int,
                  length: int):
    """The narrow grad scatter via the C core.

    ``g`` is the upstream grad of the narrowed output, flat
    row-major. Returns an ``array('f')`` of ``rows * cols``: a
    zeroed buffer with ``g`` scattered into the sliced block —
    rows ``start..start+length`` for ``dim`` 0, columns
    ``start..start+length`` of each row for ``dim`` 1; the 1-d
    case is ``rows=1, cols=numel, dim=1``. One Python->C
    crossing, plain float32 copies — bit-identical to the Python
    scatter loops in ``Tensor.narrow._bw1`` / ``_bw2``. Raises if
    C is unavailable, or if the block does not fit the parent
    shape.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python narrow backward "
                           "instead")
    if dim not in (0, 1):
        raise ValueError(f"narrow grad dim must be 0 or 1, got {dim}")
    raw = _C.narrow_grad(g, rows, cols, dim, start, length)
    out = array("f")
    out.frombytes(raw)
    return out


def narrow_scatter_into_c(dst, g, rows: int, cols: int, dim: int,
                          start: int, length: int):
    """The narrow grad scatter, in place.

    ``dst`` is a writable ``array('f')`` of ``rows * cols`` the
    caller owns (``Tensor.narrow._bw`` allocates it zeroed); ``g``
    is the upstream grad of the narrowed output, flat row-major.
    The kernel zeroes ``dst`` and scatters ``g`` into the sliced
    block — rows ``start..start+length`` for ``dim`` 0, columns
    ``start..start+length`` of each row for ``dim`` 1; the 1-d case
    is ``rows=1, cols=numel, dim=1``. One Python->C crossing, no
    bytes object allocated and no ``frombytes`` copy — the Day 28
    answer to the ``narrow_grad_c`` wrapper's 0.4–1.1 us/call of
    own time over the raw C call. Plain float32 copies, so the
    result is bit-identical to ``narrow_grad_c`` and to the Python
    scatter. Returns None. Raises if C is unavailable, or if the
    block does not fit the parent shape.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python narrow backward "
                           "instead")
    if dim not in (0, 1):
        raise ValueError(f"narrow grad dim must be 0 or 1, got {dim}")
    _C.narrow_scatter_into(dst, g, rows, cols, dim, start, length)


def narrow_fwd_c(x, rows: int, cols: int, dim: int, start: int,
                 length: int):
    """The narrow forward slice via the C core.

    ``x`` is the flat row-major parent. Returns an ``array('f')``
    holding the sliced block — rows ``start..start+length`` for
    ``dim`` 0, columns ``start..start+length`` of each row for
    ``dim`` 1; the 1-d case is ``rows=1, cols=numel, dim=1``. One
    Python->C crossing, plain float32 copies — bit-identical to
    the Python list comps in ``Tensor.narrow``. Raises if C is
    unavailable, or if the block does not fit the parent shape.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python narrow forward "
                           "instead")
    if dim not in (0, 1):
        raise ValueError(f"narrow forward dim must be 0 or 1, got {dim}")
    raw = _C.narrow_fwd(x, rows, cols, dim, start, length)
    out = array("f")
    out.frombytes(raw)
    return out


def tanh_fwd_c(x, n: int):
    """Elementwise tanh via the C core.

    ``x`` is the flat row-major input, ``n`` elements. Returns an
    ``array('f')``: ``out[i] = tanh(x[i])``, computed in double
    and stored as float32 — matches the Python ``math.tanh`` list
    comp in ``CoreTensor.tanh`` to float32 rounding. One
    Python->C crossing. Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python tanh instead")
    raw = _C.tanh_fwd(x, n)
    out = array("f")
    out.frombytes(raw)
    return out


def tanh_grads_c(g, out, n: int):
    """The tanh grad via the C core.

    ``g`` is the upstream grad, ``out`` the tanh output — both
    flat row-major, ``n`` elements. Returns an ``array('f')``:
    ``grad = g * (1 - out^2)``, the derivative read from the live
    output. One Python->C crossing, computed in double and stored
    as float32 — matches the Python loop in ``Tape.backward``'s
    OP_TANH branch bit-for-bit. Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python tanh backward instead")
    raw = _C.tanh_grads(g, out, n)
    res = array("f")
    res.frombytes(raw)
    return res


def unary_fwd_c(x, n: int, op: int):
    """One unary elementwise forward via the C core.

    ``x`` is flat row-major, ``n`` elements; ``op`` is 0 (exp),
    1 (log), 2 (neg) or 3 (tanh). Returns an ``array('f')``.
    One Python->C crossing, each element computed in double and
    stored as float32 — matches the Python list comps in
    ``Tensor.exp`` / ``log`` / ``__neg__`` / ``tanh`` to float32
    rounding. Error behaviour matches the Python path: log raises
    ValueError for x <= 0, exp raises OverflowError only when
    ``math.exp`` itself overflows the double (x > ~709) — a finite
    result above float32 range saturates to inf, as ``array('f')``
    does (the kernel stores INFINITY there). Raises if C is
    unavailable, or ValueError for an op outside 0-3.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python unary op instead")
    if op not in (0, 1, 2, 3):
        raise ValueError("unary op must be 0 (exp), 1 (log), 2 (neg) "
                         f"or 3 (tanh), got {op}")
    raw = _C.unary_fwd(x, n, op)
    out = array("f")
    out.frombytes(raw)
    return out


def unary_grads_c(g, v, n: int, op: int):
    """One unary elementwise grad via the C core.

    ``g`` is the upstream grad, ``v`` the saved input — both flat
    row-major, ``n`` elements; ``op`` is 0 (exp: ``g * exp(x)``),
    1 (log: ``g / x``), 2 (neg: ``-g``, v is ignored — pass ``g``
    itself) or 3 (tanh: ``g * (1 - tanh(x)^2)``). The grad is
    recomputed from the input on purpose: the old Python ``_bw``
    closures closed over the forward's float64 list, and reading
    the stored float32 output instead moves the grad by 1 ulp —
    which moved train_tiny_lm's trajectory (12 epochs / 0.4000
    -> 11 / 0.5588) when the kernel first read the output.
    Returns an ``array('f')``. One Python->C crossing, computed
    in double and stored as float32 — matches the Python loops in
    the ``_bw`` closures to float32 rounding. For op 1 the caller
    guarantees v > 0 (the forward already raised for x <= 0).
    Raises if C is unavailable, or ValueError for an op outside
    0-3.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python unary backward instead")
    if op not in (0, 1, 2, 3):
        raise ValueError("unary grad op must be 0 (exp), 1 (log), "
                         f"2 (neg) or 3 (tanh), got {op}")
    raw = _C.unary_grads(g, v, n, op)
    res = array("f")
    res.frombytes(raw)
    return res


def reduce_rows_c(g, rows: int, cols: int):
    """Column sums of a (rows, cols) grad via the C core.

    ``g`` is the upstream grad, flat row-major, ``rows * cols``
    elements. Returns an ``array('f')`` of ``cols`` column sums:
    ``out[c] = sum_r g[r * cols + c]``. One Python->C crossing,
    each column accumulated in double in row order and stored as
    float32 — matches ``Tensor._reduce_grad``'s Python loop to
    float32 rounding. Raises if C is unavailable. The caller only
    uses this kernel for the (m, n) -> (n,) broadcast reduction
    (a bias grad); the same-shape and scalar cases never reach it.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python _reduce_grad instead")
    raw = _C.reduce_rows(g, rows, cols)
    out = array("f")
    out.frombytes(raw)
    return out


def broadcast_op_c(a, b, rows: int, cols: int, op: int):
    """One broadcast elementwise op via the C core.

    ``a`` is flat row-major (``rows * cols`` elements), ``b`` is one
    row (``cols`` elements) broadcast down the rows:
    ``out[i] = a[i] OP b[i % cols]``. ``op`` is 0 (add), 1 (sub) or
    2 (mul); anything else raises ``ValueError``. ``rows=1``,
    ``cols=n`` is the same-shape case; ``rows=m``, ``cols=n`` is
    the (m, n) + (n,) bias-add case. One Python->C crossing, each
    element computed in double and stored as float32 — matches
    ``Tensor.__add__`` / ``__sub__`` / ``__mul__``'s Python list
    comps to float32 rounding for tensor operands (whose elements
    are already float32 values). A Python scalar must NOT ride as
    ``rows=n``, ``cols=1`` here: the kernel would read it from a
    float32 buffer, rounding it first, while the Python list comps
    use the full float64 scalar — a 1-ulp difference for a
    non-exact scalar such as 1/sqrt(8) (Day 28). Scalar forwards
    use ``scalar_op_c`` instead (it takes ``s`` as a double); the
    tape's ``_elementwise_c`` scalar case is exempt because the
    tape wraps scalars into 0-d float32 tensors first, so both
    its paths read the same rounded value. The 0-d *Tensor*
    operand (Day 29: ``row - Tensor([m])``) is exempt for the same
    reason — the () Tensor's value is already float32, and the
    Python fallback reads ``float(b._data[0])``, the exact same
    value. Raises if C is unavailable. Division is not an op here
    (Python float division by zero raises, C would return inf) —
    ``div`` keeps its Python path. The kernel's operand order is
    fixed (matrix first, row second), so a caller with the reversed
    orientation swaps commutative operands itself or keeps the
    Python path — ``Tensor`` only calls it with ``self`` as the
    matrix, the tape (``_elementwise_c``) swaps add/mul and keeps
    Python for sub.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python broadcast op instead")
    if op not in (0, 1, 2):
        raise ValueError(f"broadcast op must be 0 (add), 1 (sub) or "
                         f"2 (mul), got {op}")
    raw = _C.broadcast_op(a, b, rows, cols, op)
    out = array("f")
    out.frombytes(raw)
    return out


def scalar_grad_c(g, s: float, n: int, op: int):
    """One scalar elementwise grad via the C core.

    ``g`` is the upstream grad, flat row-major, ``n`` elements;
    ``s`` is the Python scalar the forward multiplied (op 0) or
    divided (op 1) by. Returns an ``array('f')``: ``g * s`` or
    ``g / s``. One Python->C crossing, each element computed in
    double and stored as float32 — matches the Python list comps
    in ``Tensor.__mul__`` / ``__truediv__``'s scalar ``_bw`` to
    float32 rounding. Raises if C is unavailable. The caller only
    uses op 1 when ``s != 0.0`` (Python float division by zero
    raises ZeroDivisionError; the C kernel would return inf).
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python scalar grad instead")
    if op not in (0, 1):
        raise ValueError(f"scalar grad op must be 0 (mul) or 1 (div), "
                         f"got {op}")
    raw = _C.scalar_grad(g, s, n, op)
    out = array("f")
    out.frombytes(raw)
    return out


def scalar_op_c(x, s: float, n: int, op: int):
    """One scalar elementwise forward via the C core.

    ``x`` is flat row-major, ``n`` elements; ``s`` is the Python
    scalar to add (op 0), subtract (op 1) or multiply (op 2) by.
    Returns an ``array('f')``. One Python->C crossing, each element
    computed in double and stored as float32 — matches the Python
    list comps in ``Tensor.__add__`` / ``__sub__`` / ``__mul__``'s
    scalar forwards exactly. ``s`` is passed as a double on purpose:
    the broadcast kernel rounds its operand to float32 first, which
    differs by 1 ulp for a non-exact scalar such as SDPA's
    1/sqrt(8) (Day 28 probe: that rounding moved train_tiny_lm's
    epoch 1 from 10.1170 to 10.1171 and its stopping epoch 12 to
    17). Division is not an op (Python float division by zero
    raises ZeroDivisionError; the C kernel would return inf).
    Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python scalar op instead")
    if op not in (0, 1, 2):
        raise ValueError(f"scalar op must be 0 (add), 1 (sub) or 2 (mul), "
                         f"got {op}")
    raw = _C.scalar_op(x, s, n, op)
    out = array("f")
    out.frombytes(raw)
    return out


def accum_into_c(dst, src):
    """In-place ``dst[i] += src[i]`` via the C core.

    ``dst`` and ``src`` are ``array('f')`` of the same length
    (grad buffers — the stored grad and the new grad). One
    Python->C crossing, computed in double and stored as float32
    — matches the Python ``arr[i] += x`` loop bit-for-bit. The C
    path for the accumulation loop in ``Tensor._accum`` and
    ``Tape._accum`` (Day 18's profile: ``_accum`` 1.40s own over
    67,887 calls per tiny-LM epoch). Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python accumulation loop "
                           "instead")
    _C.accum(dst, src)


def adam_step_c(p, g, m, v, lr: float, b1: float, b2: float,
                bc1: float, bc2: float, eps: float, wd: float,
                decoupled: bool):
    """One Adam/AdamW step for one param via the C core, in place.

    ``p`` / ``g`` are ``array('f')`` (param / grad), ``m`` / ``v``
    are ``array('d')`` moments — float64, the same doubles the old
    list state held, so ``state_dict`` values are unchanged. With
    ``decoupled=False`` (Adam) weight decay goes into the grad
    (``gi = g + wd*p``); with ``decoupled=True`` (AdamW) the decay
    ``p -= lr*wd*p`` is stored float32 first, then ``gi = g`` —
    exactly ``optim.Adam.step`` / ``optim.AdamW.step``'s order, so
    params and moments are bit-identical to the Python loop. One
    Python->C crossing per param. Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python Adam loop instead")
    _C.adam_step(p, g, m, v, lr, b1, b2, bc1, bc2, eps, wd,
                 1 if decoupled else 0)


def clip_grads_c(grad_arrays, max_norm: float) -> float:
    """``clip_grad_norm_`` via the C core, in place; returns the
    pre-clip total L2 norm.

    ``grad_arrays`` is a list of ``array('f')`` grad buffers. One
    Python->C crossing for all of them: the sum of squares uses
    Neumaier compensated summation in element order, matching
    CPython 3.12's ``sum()`` in ``optim.clip_grad_norm_``'s Python
    path (Day 25 — a naive sum differs by ~1 ulp and would move
    the scale across the toggle). No scaling when the norm is
    already within budget or zero. Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python clip instead")
    return _C.clip_grads(grad_arrays, float(max_norm))


def sum_all_c(x, n: int) -> float:
    """Neumaier compensated sum of ``n`` float32 elements via C.

    Matches ``sum(float(v) for v in x)`` on CPython 3.12 exactly
    (its ``sum()`` is Neumaier-compensated — Day 25), so the
    scalar branch of ``Tensor._reduce_grad`` is bit-identical
    across the toggle. Raises if C is unavailable.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use the pure-Python sum instead")
    return _C.sum_all(x, n)


def matmul(a, b, m: int, k: int, n: int, block: int = DEFAULT_BLOCK):
    """DarkCore's default matmul: C tiled kernel when built, else rows.

    ``matmul_tiled`` is the reference tiled kernel (always available);
    this dispatcher picks the fastest available path.
    """
    if C_AVAILABLE:
        return matmul_c(a, b, m, k, n, block)
    return matmul_rows(a, b, m, k, n)


# -- fused linear + relu -------------------------------------------------------

def fused_linear_relu_raw(x, w, b, batch: int, in_f: int, out_f: int):
    """One pass: out = relu(x @ W.T + b). No intermediate tensors.

    ``x`` is (batch, in_f), ``w`` is (out_f, in_f), ``b`` is (out_f,).
    Accumulates i-k-j (one scalar of x fans out over a whole output row),
    then bias + ReLU in a second sweep over the output row only.
    Returns ``(out_array, mask)`` where ``mask`` is a bytearray of 0/1
    (1 where the pre-ReLU value was > 0) — the only thing backward needs.
    """
    out = array("f", bytes(4 * batch * out_f))
    for i in range(batch):
        x_row = i * in_f
        o_row = i * out_f
        for k2 in range(in_f):
            xv = x[x_row + k2]
            for j in range(out_f):
                out[o_row + j] += xv * w[j * in_f + k2]
    mask = bytearray(batch * out_f)
    for i in range(batch * out_f):
        v = out[i] + b[i % out_f]
        if v > 0.0:
            out[i] = v
            mask[i] = 1
        else:
            out[i] = 0.0
    return out, mask


def fused_linear_relu_c(x, w, b, batch: int, in_f: int, out_f: int):
    """Fused linear+ReLU via the C core. Returns (out_array, mask)."""
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py")
    raw_out, raw_mask = _C.fused_linear_relu(x, w, b, batch, in_f, out_f)
    out = array("f")
    out.frombytes(raw_out)
    return out, bytearray(raw_mask)


# -- tape autograd --------------------------------------------------------------

def _reduce_grad_into(g, grad_shape, target_shape, pool):
    """Reduce a grad (flat array, ``grad_shape``) to ``target_shape``.

    Returns ``(buf, from_pool)``. When the shapes already match,
    ``(g, False)`` — no allocation, nothing to release. Otherwise the
    reduction is computed into a pooled buffer, and the caller must
    ``pool.release(buf)`` after accumulating from it (``_accum``
    copies, so releasing right after is safe). This is what keeps
    tape backward from allocating a fresh array per add/mul record.
    """
    if grad_shape == target_shape:
        return g, False
    if target_shape == ():
        buf = pool.acquire_dirty(1)  # single element, set below
        buf[0] = sum(g)
        return buf, True
    if len(grad_shape) == 2 and len(target_shape) == 1:
        rows, cols = grad_shape
        if C_AVAILABLE:
            # Day 21: one C call for the column sums (double
            # accumulation in row order, float32 store — the same
            # rounding as the Python loop below). The pooled buffer
            # is fully overwritten by the slice assignment (a C
            # memcpy), so acquire_dirty is correct; the caller
            # still releases it after _accum, as before.
            buf = pool.acquire_dirty(cols)
            buf[:] = reduce_rows_c(g, rows, cols)
            return buf, True
        buf = pool.acquire(cols)  # zeroed: the rows are summed into it
        for r in range(rows):
            base = r * cols
            for c in range(cols):
                buf[c] += g[base + c]
        return buf, True
    raise ValueError(f"cannot reduce grad {grad_shape} to {target_shape}")


def _expand_into(t, shape, pool):
    """Expand ``t``'s data to ``shape`` (the add/mul broadcast rules).

    Returns ``(flat, from_pool)``. When ``t`` already has ``shape``,
    ``(t._data, False)`` — no allocation. Otherwise the expansion is
    written into a pooled buffer, and the caller must release it after
    use. Only the broadcast shapes ``_broadcast_pair`` supports are
    handled here (same shape, scalar, or (m, n) with a (n,) row).
    """
    if t.shape == shape:
        return t._data, False
    if t.shape == ():
        buf = pool.acquire_dirty(_numel(shape))  # fully overwritten below
        v = float(t._data[0])
        for i in range(len(buf)):
            buf[i] = v
        return buf, True
    if len(shape) == 2 and len(t.shape) == 1 and shape[1] == t.shape[0]:
        rows, cols = shape
        buf = pool.acquire_dirty(rows * cols)  # fully overwritten below
        for r in range(rows):
            base = r * cols
            for c in range(cols):
                buf[base + c] = t._data[c]
        return buf, True
    raise ValueError(f"cannot broadcast {t.shape} to {shape}")


def _broadcast_pair(a, b):
    """Return (a_flat, b_flat_expanded, out_shape) for add/mul."""
    if a.shape == b.shape:
        return a._data, b._data, a.shape
    if b.shape == ():
        return a._data, array("f", [float(b._data[0])] * a.numel), a.shape
    if a.shape == ():
        return array("f", [float(a._data[0])] * b.numel), b._data, b.shape
    if len(a.shape) == 2 and len(b.shape) == 1 and a.shape[1] == b.shape[0]:
        rows, cols = a.shape
        return a._data, array("f", [float(b._data[c]) for _ in range(rows)
                                    for c in range(cols)]), a.shape
    if len(b.shape) == 2 and len(a.shape) == 1 and b.shape[1] == a.shape[0]:
        rows, cols = b.shape
        return array("f", [float(a._data[c]) for _ in range(rows)
                           for c in range(cols)]), b._data, b.shape
    raise ValueError(f"cannot broadcast {a.shape} and {b.shape}")


def _elementwise_c(a, b, op):
    """Forward of a tape elementwise op via the C broadcast kernel.

    Returns ``(out_array, shape)`` or ``None`` when the C path does
    not apply. ``op`` is 0 (add), 1 (sub) or 2 (mul) — the ops
    ``broadcast_op_c`` supports; div returns ``None`` (the kernel
    has no div: Python float division by zero raises, C would
    return inf). The kernel computes ``out[i] = x[i] OP y[i % cols]``
    with ``x`` the matrix and ``y`` one row, so the matrix must come
    first: same-shape and (m, n) OP (n,) use it directly, a scalar
    operand rides as cols=1, and the reversed (n,) OP (m, n)
    orientation swaps the operands for the commutative ops
    (add/mul) and keeps the Python path for sub. Incompatible
    shapes return ``None`` so the Python path raises as before.
    Safe for the tape backward: backward recomputes its expansions
    from the live operand arrays (``_expand_into``), so the
    forward's expanded lists are never needed — unlike
    ``Tensor.__mul__``, whose Python-fallback backward reads them.
    """
    if not C_AVAILABLE or op not in (0, 1, 2):
        return None
    if a.shape == b.shape:
        return broadcast_op_c(a._data, b._data, 1, a.numel, op), a.shape
    if b.shape == ():
        # Scalar on the right: cols=1, so b[i % 1] is always b[0].
        # (Both-scalar is same-shape above, so a is 1-d/2-d here.)
        return broadcast_op_c(a._data, b._data, a.numel, 1, op), a.shape
    if a.shape == ():
        if op in (0, 2):  # commutative: swap so the matrix is first
            return broadcast_op_c(b._data, a._data, b.numel, 1, op), b.shape
        return None  # scalar - matrix keeps the Python path
    if len(a.shape) == 2 and len(b.shape) == 1 and a.shape[1] == b.shape[0]:
        rows, cols = a.shape
        return broadcast_op_c(a._data, b._data, rows, cols, op), a.shape
    if len(b.shape) == 2 and len(a.shape) == 1 and b.shape[1] == a.shape[0]:
        if op in (0, 2):  # commutative: swap so the matrix is first
            rows, cols = b.shape
            return broadcast_op_c(b._data, a._data, rows, cols, op), b.shape
        return None  # row - matrix keeps the Python path
    return None


class Tape:
    """The graph: flat lists, no closures, no recursion.

    ``values`` — CoreTensors in creation order. ``records`` — one tuple
    per op: ``(op_code, out_idx, in_idx_tuple, saved)``. ``grads`` —
    one ``array('f')`` (or None) per value, same indexing as ``values``.
    Backward is one iterative loop over ``records`` in reverse.
    """

    def __init__(self):
        self.values: list = []
        self.records: list = []
        self.grads: list = []
        self.pool = BufferPool()

    def leaf(self, data, shape=None):
        """Create a tracked leaf value on this tape.

        Pass an ``array('f')`` directly when you have one: the leaf
        copies it in C (``array('f', data)``), while ``list(array)``
        first builds one Python float per element and then converts
        back — at emb size (6,144) that is ~292 us vs ~35 us per
        leaf (Day 19 audit). A plain list is copied the same way
        either way; the leaf always owns its own copy, so mutating
        the source afterwards never changes the leaf.
        """
        t = CoreTensor(data, shape, requires_grad=True, tape=self,
                       idx=len(self.values))
        self.values.append(t)
        self.grads.append(None)
        return t

    def _register(self, t):
        """Give ``t`` an index on this tape (no-op if already on it)."""
        if t._tape is self:
            return t._idx
        if t._tape is not None:
            raise ValueError("CoreTensor belongs to a different Tape")
        t._tape = self
        t._idx = len(self.values)
        self.values.append(t)
        self.grads.append(None)
        return t._idx

    def _new(self, data, shape, op, ins, saved):
        t = CoreTensor(data, shape, requires_grad=True, tape=self,
                       idx=len(self.values))
        self.values.append(t)
        self.grads.append(None)
        self.records.append((op, t._idx, tuple(i._idx for i in ins), saved))
        return t

    def _accum(self, idx, g) -> None:
        cur = self.grads[idx]
        if cur is None:
            self.grads[idx] = array("f", g)
        else:
            # Day 19: the in-place loop goes through the C kernel
            # when built (same values, bit-for-bit — double add,
            # float32 store, like the Python loop). ``g`` is always
            # an array('f') here (pool buffers and C grads); a list
            # keeps the Python loop.
            if C_AVAILABLE and isinstance(g, array):
                accum_into_c(cur, g)
            else:
                for i in range(len(cur)):
                    cur[i] += g[i]

    def backward(self, out) -> None:
        """Reverse-mode autodiff from scalar ``out`` — one reverse loop.

        Replays *every* record on the tape, so call it once per graph:
        a second call re-accumulates the earlier graphs' grads (their
        output grads are still set), it does not start fresh.
        """
        if out._tape is not self:
            raise ValueError("backward() called on a value from another Tape")
        if out.numel != 1:
            raise ValueError("backward() needs a scalar tensor")
        self.grads[out._idx] = array("f", [1.0])
        values, grads, pool = self.values, self.grads, self.pool
        for op, oidx, ins, saved in reversed(self.records):
            g = grads[oidx]
            if g is None:
                continue
            out_t = values[oidx]
            if op == OP_ADD:
                for idx in ins:
                    v = values[idx]
                    if v.requires_grad:
                        red, owned = _reduce_grad_into(g, out_t.shape,
                                                       v.shape, pool)
                        self._accum(idx, red)
                        if owned:
                            pool.release(red)
            elif op == OP_MUL:
                a, b = values[ins[0]], values[ins[1]]
                if C_AVAILABLE and a.shape == out_t.shape \
                        and b.shape == out_t.shape \
                        and (a.requires_grad or b.requires_grad):
                    # Day 21: one C call for both grads (grad_a =
                    # G * B, grad_b = G * A) — the same kernel
                    # Tensor.__mul__._bw uses (Day 19). Same-shape
                    # only: a broadcast operand still needs the
                    # expansion + reduction below. The C arrays are
                    # fresh; _accum copies them, so nothing pooled
                    # is involved and nothing is released.
                    ga, gb = mul_grads_c(g, a._data, b._data,
                                         out_t.numel)
                    if a.requires_grad:
                        self._accum(ins[0], ga)
                    if b.requires_grad:
                        self._accum(ins[1], gb)
                    continue
                # grad wrt a = g * b (expanded to out shape), then reduce;
                # grad wrt b = g * a, likewise. The expansions and the
                # products are pooled scratch, released after _accum
                # (which copies, so nothing it keeps points at them).
                if a.requires_grad:
                    b_full, b_owned = _expand_into(b, out_t.shape, pool)
                    ga = pool.acquire_dirty(out_t.numel)
                    for i in range(out_t.numel):
                        ga[i] = g[i] * b_full[i]
                    red, red_owned = _reduce_grad_into(ga, out_t.shape,
                                                       a.shape, pool)
                    self._accum(ins[0], red)
                    if red_owned:
                        pool.release(red)
                    pool.release(ga)
                    if b_owned:
                        pool.release(b_full)
                if b.requires_grad:
                    a_full, a_owned = _expand_into(a, out_t.shape, pool)
                    gb = pool.acquire_dirty(out_t.numel)
                    for i in range(out_t.numel):
                        gb[i] = g[i] * a_full[i]
                    red, red_owned = _reduce_grad_into(gb, out_t.shape,
                                                       b.shape, pool)
                    self._accum(ins[1], red)
                    if red_owned:
                        pool.release(red)
                    pool.release(gb)
                    if a_owned:
                        pool.release(a_full)
            elif op == OP_SUB:
                a, b = values[ins[0]], values[ins[1]]
                # grad wrt a = g (reduced); grad wrt b = -g (reduced).
                # The negated grad is pooled scratch, released after
                # _accum (which copies, so nothing it keeps points
                # at it) — same pattern as the MUL branch.
                if a.requires_grad:
                    red, owned = _reduce_grad_into(g, out_t.shape,
                                                   a.shape, pool)
                    self._accum(ins[0], red)
                    if owned:
                        pool.release(red)
                if b.requires_grad:
                    neg = pool.acquire_dirty(out_t.numel)
                    for i in range(out_t.numel):
                        neg[i] = -g[i]
                    red, owned = _reduce_grad_into(neg, out_t.shape,
                                                   b.shape, pool)
                    self._accum(ins[1], red)
                    if owned:
                        pool.release(red)
                    pool.release(neg)
            elif op == OP_DIV:
                a, b = values[ins[0]], values[ins[1]]
                # grad wrt a = g / b; grad wrt b = -g * a / b**2
                # (both expanded to out shape, then reduced). The
                # expansions are computed once and shared by the two
                # grads; everything pooled is released after _accum.
                if not (a.requires_grad or b.requires_grad):
                    continue
                b_full, b_owned = _expand_into(b, out_t.shape, pool)
                a_full, a_owned = _expand_into(a, out_t.shape, pool)
                if a.requires_grad:
                    ga = pool.acquire_dirty(out_t.numel)
                    for i in range(out_t.numel):
                        ga[i] = g[i] / b_full[i]
                    red, owned = _reduce_grad_into(ga, out_t.shape,
                                                   a.shape, pool)
                    self._accum(ins[0], red)
                    if owned:
                        pool.release(red)
                    pool.release(ga)
                if b.requires_grad:
                    gb = pool.acquire_dirty(out_t.numel)
                    for i in range(out_t.numel):
                        gb[i] = -g[i] * a_full[i] / (b_full[i] * b_full[i])
                    red, owned = _reduce_grad_into(gb, out_t.shape,
                                                   b.shape, pool)
                    self._accum(ins[1], red)
                    if owned:
                        pool.release(red)
                    pool.release(gb)
                if a_owned:
                    pool.release(a_full)
                if b_owned:
                    pool.release(b_full)
            elif op == OP_MATMUL:
                a, b = values[ins[0]], values[ins[1]]
                m, k = a.shape
                _, n = b.shape
                if not (a.requires_grad or b.requires_grad):
                    continue
                if C_AVAILABLE:
                    # One C call for both grads: no transpose buffers,
                    # no per-call row-list building (the next allocation
                    # hotspot after the Day 13 pooling). The C grads
                    # match the Python path to float32 rounding.
                    ga, gb = matmul_grads_c(g, a._data, b._data, m, k, n)
                    if a.requires_grad:
                        self._accum(ins[0], ga)
                    if b.requires_grad:
                        self._accum(ins[1], gb)
                else:
                    if a.requires_grad:
                        bt = pool.acquire_dirty(n * k)
                        _transpose_into(b._data, k, n, bt)
                        tmp = pool.acquire_dirty(m * k)
                        matmul_rows_into(g, bt, m, n, k, tmp)
                        self._accum(ins[0], tmp)
                        pool.release(tmp)
                        pool.release(bt)
                    if b.requires_grad:
                        at = pool.acquire_dirty(k * m)
                        _transpose_into(a._data, m, k, at)
                        tmp = pool.acquire_dirty(k * n)
                        matmul_rows_into(at, g, k, m, n, tmp)
                        self._accum(ins[1], tmp)
                        pool.release(tmp)
                        pool.release(at)
            elif op == OP_RELU:
                v = values[ins[0]]
                if v.requires_grad:
                    mask = saved
                    ga = pool.acquire_dirty(v.numel)
                    for i in range(v.numel):
                        ga[i] = g[i] if mask[i] else 0.0
                    self._accum(ins[0], ga)
                    pool.release(ga)
            elif op == OP_SUM:
                v = values[ins[0]]
                if v.requires_grad:
                    gv = float(g[0])
                    buf = pool.acquire_dirty(v.numel)
                    for i in range(v.numel):
                        buf[i] = gv
                    self._accum(ins[0], buf)
                    pool.release(buf)
            elif op == OP_GATHER:
                v = values[ins[0]]
                if v.requires_grad:
                    rows, cols = v.shape
                    idxs = saved  # tuple of row indices
                    # Scatter-add: a row used twice gets the sum of
                    # both grads (what an Embedding lookup needs).
                    # Zeroed pool buffer — rows are summed into it.
                    buf = pool.acquire(v.numel)
                    for r, i in enumerate(idxs):
                        base = r * cols
                        tgt = i * cols
                        for c in range(cols):
                            buf[tgt + c] += g[base + c]
                    self._accum(ins[0], buf)
                    pool.release(buf)
            elif op == OP_FUSED_LINEAR_RELU:
                x, w, b = values[ins[0]], values[ins[1]], values[ins[2]]
                batch, in_f = x.shape
                out_f, _ = w.shape
                mask = saved
                d = pool.acquire_dirty(batch * out_f)
                for i in range(batch * out_f):
                    d[i] = g[i] if mask[i] else 0.0
                if b.requires_grad:
                    gb = pool.acquire(out_f)  # zeroed: rows are summed into it
                    for i in range(batch):
                        base = i * out_f
                        for j in range(out_f):
                            gb[j] += d[base + j]
                    self._accum(ins[2], gb)
                    pool.release(gb)
                if x.requires_grad or w.requires_grad:
                    if C_AVAILABLE:
                        # Day 20: one C call for both matmul grads.
                        # grad_x = d @ W and grad_w = d.T @ x are
                        # exactly matmul_t_grads' two returns
                        # (G @ B, G.T @ A) with G = d, A = x, B = w —
                        # no transpose buffer, no row-list building.
                        # The Python path below (two matmul_rows_into
                        # calls + a transpose) stays as the fallback.
                        ga, gw = matmul_t_grads_c(
                            d, x._data, w._data, batch, in_f, out_f)
                        if x.requires_grad:
                            self._accum(ins[0], ga)
                        if w.requires_grad:
                            self._accum(ins[1], gw)
                    else:
                        if x.requires_grad:
                            tmp = pool.acquire_dirty(batch * in_f)
                            matmul_rows_into(d, w._data, batch, out_f,
                                             in_f, tmp)
                            self._accum(ins[0], tmp)
                            pool.release(tmp)
                        if w.requires_grad:
                            dt = pool.acquire_dirty(out_f * batch)
                            _transpose_into(d, batch, out_f, dt)
                            tmp = pool.acquire_dirty(out_f * in_f)
                            matmul_rows_into(dt, x._data, out_f, batch,
                                             in_f, tmp)
                            self._accum(ins[1], tmp)
                            pool.release(tmp)
                            pool.release(dt)
                pool.release(d)
            elif op == OP_SOFTMAX:
                v = values[ins[0]]
                if v.requires_grad:
                    # grad_i = s_i * (g_i - sum_j g_j * s_j) per slice,
                    # with s the saved output values (the live output
                    # is immutable during backward, so reading it is
                    # safe). Same formula as Tensor.softmax._bw.
                    s = values[oidx]._data
                    buf = pool.acquire_dirty(v.numel)
                    for sl in saved:
                        dot = 0.0
                        for i in sl:
                            dot += g[i] * s[i]
                        for i in sl:
                            buf[i] = s[i] * (g[i] - dot)
                    self._accum(ins[0], buf)
                    pool.release(buf)
            elif op == OP_LAYERNORM:
                v = values[ins[0]]
                if v.requires_grad:
                    # dx = inv * (dy - mean(dy) - x_hat * mean(dy*x_hat))
                    # per slice; x_hat + inv_std + slices are the saved
                    # values. Same formula as Tensor.layer_norm._bw.
                    x_hat, inv_std, slices = saved
                    buf = pool.acquire_dirty(v.numel)
                    for k, (s0, e0) in enumerate(slices):
                        n = e0 - s0
                        inv = inv_std[k]
                        mean_dy = 0.0
                        mean_dy_xh = 0.0
                        for i in range(s0, e0):
                            mean_dy += g[i]
                            mean_dy_xh += g[i] * x_hat[i]
                        mean_dy /= n
                        mean_dy_xh /= n
                        for i in range(s0, e0):
                            buf[i] = inv * (g[i] - mean_dy
                                            - x_hat[i] * mean_dy_xh)
                    self._accum(ins[0], buf)
                    pool.release(buf)
            elif op == OP_TANH:
                v = values[ins[0]]
                if v.requires_grad:
                    # grad = g * (1 - out^2), out read from the live
                    # output (immutable during backward).
                    if C_AVAILABLE:
                        # Day 26: one C call for the whole grad —
                        # the tanh backward is the biggest remaining
                        # Python branch in the tape block (0.108 ms
                        # in isolation, 4.3% of the step). The C
                        # array is fresh, so _accum copies it (same
                        # as the matmul / GELU branches) — no pool
                        # buffer is needed. The Python loop below
                        # stays as the fallback.
                        gx = tanh_grads_c(g, values[oidx]._data,
                                          v.numel)
                        self._accum(ins[0], gx)
                        continue
                    s = values[oidx]._data
                    buf = pool.acquire_dirty(v.numel)
                    for i in range(v.numel):
                        buf[i] = g[i] * (1.0 - s[i] * s[i])
                    self._accum(ins[0], buf)
                    pool.release(buf)
            elif op == OP_GELU:
                v = values[ins[0]]
                if v.requires_grad:
                    # Exact-tanh GELU: g(x) = 0.5*x*(1+tanh(u)),
                    # u = c*(x+a*x^3). dg/dx = 0.5*(1+t) +
                    # 0.5*x*(1-t^2)*c*(1+3*a*x^2), with t = tanh(u)
                    # saved from forward; x is read from the live
                    # input (immutable during backward — same
                    # pattern as tanh).
                    t = saved
                    if C_AVAILABLE:
                        # Day 22: one C call for the whole grad.
                        # The C array is fresh, so _accum copies it
                        # (same as the matmul branch) — no pool
                        # buffer is needed. The Python loop below
                        # stays as the fallback.
                        gx = gelu_grads_c(g, v._data, t, v.numel)
                        self._accum(ins[0], gx)
                        continue
                    xd = v._data
                    buf = pool.acquire_dirty(v.numel)
                    for i in range(v.numel):
                        x = xd[i]
                        ti = t[i]
                        buf[i] = g[i] * (0.5 * (1.0 + ti)
                                         + 0.5 * x * (1.0 - ti * ti)
                                         * _GELU_C
                                         * (1.0 + 3.0 * _GELU_A * x * x))
                    self._accum(ins[0], buf)
                    pool.release(buf)
            elif op == OP_TRANSPOSE:
                v = values[ins[0]]
                if v.requires_grad:
                    # Grad of a transpose is the transpose of the grad.
                    rows, cols = v.shape
                    buf = pool.acquire_dirty(v.numel)
                    for r in range(rows):
                        for c in range(cols):
                            buf[r * cols + c] = g[c * rows + r]
                    self._accum(ins[0], buf)
                    pool.release(buf)
            else:
                raise ValueError(f"unknown op code {op}")


class CoreTensor:
    """A value in DarkCore: flat ``array('f')`` + shape + a Tape slot.

    Values are immutable by convention during a forward/backward pass
    (the optimizer updates leaf data in place only *after* backward).
    ``grad`` is the raw ``array('f')`` accumulated on this value's Tape,
    or None.
    """

    __slots__ = ("_data", "shape", "requires_grad", "_tape", "_idx")

    def __init__(self, data=None, shape=None, requires_grad: bool = False,
                 tape=None, idx: int = -1):
        if data is None:
            data = 0.0
        if isinstance(data, CoreTensor):
            # Copy in C: ``array("f", other._data)`` copies without a
            # Python-level float loop (the old ``list(...)`` ran one
            # per construction — and the tape rebuilds ~11 leaves per
            # step, so this is the tape's cheapest win).
            self._data: array = array("f", data._data)
            inferred = data.shape
        elif isinstance(data, array):
            # Same: the constructor copies in C, no ``[float(x) ...]``.
            self._data = array("f", data)
            inferred = shape if shape is not None else (len(data),)
        elif isinstance(data, list):
            # Fast path (Day 18, mirrors Tensor's Day 17 fast path):
            # a flat list of numbers goes straight to the array
            # constructor, which converts to float32 in C — skipping
            # ``_flatten``'s Python list comp. Nested lists raise
            # TypeError from the constructor and fall back to
            # ``_flatten``, which also keeps the old behaviour for
            # non-numeric elements (e.g. the string "1.5" still
            # converts via ``float()``).
            try:
                self._data = array("f", data)
                inferred = shape if shape is not None else (len(data),)
            except TypeError:
                flat, inferred = _flatten(data)
                self._data = array("f", flat)
        else:
            flat, inferred = _flatten(data)
            if inferred is None:
                inferred = shape
            self._data = array("f", flat)
        if shape is not None:
            shape_t = tuple(shape)
            if _numel(shape_t) != len(self._data):
                raise ValueError(
                    f"shape {shape_t} needs {_numel(shape_t)} elements, "
                    f"got {len(self._data)}")
            inferred = shape_t
        self.shape: tuple = tuple(inferred)
        self.requires_grad = bool(requires_grad)
        self._tape = tape
        self._idx = idx

    @classmethod
    def zeros(cls, shape, requires_grad: bool = False):
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        return cls([0.0] * _numel(shape), shape=shape,
                   requires_grad=requires_grad)

    @classmethod
    def randn(cls, shape, seed=None, requires_grad: bool = False):
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        rng = random.Random(seed)
        return cls([rng.gauss(0.0, 1.0) for _ in range(_numel(shape))],
                   shape=shape, requires_grad=requires_grad)

    @property
    def numel(self) -> int:
        return _numel(self.shape)

    @property
    def grad(self):
        if self._tape is None or self._idx < 0:
            return None
        return self._tape.grads[self._idx]

    def tolist(self) -> list:
        if self.shape == ():
            return float(self._data[0])
        if len(self.shape) == 1:
            return [float(x) for x in self._data]
        if len(self.shape) == 2:
            rows, cols = self.shape
            return [[float(self._data[r * cols + c]) for c in range(cols)]
                    for r in range(rows)]
        return [float(x) for x in self._data]

    def item(self) -> float:
        if self.numel != 1:
            raise ValueError(f"item() needs 1 element, got {self.numel}")
        return float(self._data[0])

    def detach(self):
        return CoreTensor(list(self._data), shape=self.shape)

    def zero_grad(self) -> None:
        if self._tape is not None and self._idx >= 0:
            self._tape.grads[self._idx] = None

    def backward(self) -> None:
        if self._tape is None:
            raise ValueError("backward() needs a value on a Tape — "
                             "create leaves with Tape.leaf()")
        self._tape.backward(self)

    # -- tape-aware ops -------------------------------------------------------
    def _tape_for(self, other):
        tape = self._tape or (other._tape if isinstance(other, CoreTensor) else None)
        if tape is None:
            return None, None
        tape._register(self)
        if isinstance(other, CoreTensor):
            tape._register(other)
        return tape, other

    @staticmethod
    def _as_core(x):
        return x if isinstance(x, CoreTensor) else CoreTensor(x)

    def __add__(self, other):
        other = self._as_core(other)
        # Day 24: the C broadcast kernel does the forward in one
        # call when the shapes fit (same-shape, scalar, or the
        # (m, n) + (n,) broadcast) — the tape block's forward is
        # 62.7% of its step and adds are its biggest aggregate
        # Python cost (7 records, 0.170 ms each in isolation).
        # The Python list comp stays as the fallback (and for the
        # reversed sub orientation, which the kernel cannot do).
        got = _elementwise_c(self, other, 0)
        if got is None:
            a_flat, b_flat, shape = _broadcast_pair(self, other)
            out = array("f", [float(a) + float(b)
                              for a, b in zip(a_flat, b_flat)])
        else:
            out, shape = got
        tape, _ = self._tape_for(other)
        if tape is None:
            return CoreTensor(out, shape)
        return tape._new(out, shape, OP_ADD, (self, other), None)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        other = self._as_core(other)
        # Day 24: same C forward as __add__ (mul is op 2) — the
        # block's 2 mul records are 0.176 ms each in isolation.
        got = _elementwise_c(self, other, 2)
        if got is None:
            a_flat, b_flat, shape = _broadcast_pair(self, other)
            out = array("f", [float(a) * float(b)
                              for a, b in zip(a_flat, b_flat)])
        else:
            out, shape = got
        tape, _ = self._tape_for(other)
        if tape is None:
            return CoreTensor(out, shape)
        return tape._new(out, shape, OP_MUL, (self, other), None)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __sub__(self, other):
        other = self._as_core(other)
        # Day 24: same C forward as __add__ (sub is op 1). The
        # reversed (n,) - (m, n) orientation keeps the Python path
        # — the kernel's operand order cannot express it.
        got = _elementwise_c(self, other, 1)
        if got is None:
            a_flat, b_flat, shape = _broadcast_pair(self, other)
            out = array("f", [float(a) - float(b)
                              for a, b in zip(a_flat, b_flat)])
        else:
            out, shape = got
        tape, _ = self._tape_for(other)
        if tape is None:
            return CoreTensor(out, shape)
        return tape._new(out, shape, OP_SUB, (self, other), None)

    def __rsub__(self, other):
        return self._as_core(other).__sub__(self)

    def __truediv__(self, other):
        other = self._as_core(other)
        # No C forward for div (the kernel has no div op: Python
        # float division by zero raises ZeroDivisionError, C would
        # return inf) — the Python list comp is the only path.
        a_flat, b_flat, shape = _broadcast_pair(self, other)
        out = array("f", [float(a) / float(b) for a, b in zip(a_flat, b_flat)])
        tape, _ = self._tape_for(other)
        if tape is None:
            return CoreTensor(out, shape)
        return tape._new(out, shape, OP_DIV, (self, other), None)

    def __rtruediv__(self, other):
        return self._as_core(other).__truediv__(self)

    def __matmul__(self, other):
        other = self._as_core(other)
        if len(self.shape) != 2 or len(other.shape) != 2:
            raise ValueError("matmul only supports 2-d CoreTensors")
        m, k1 = self.shape
        k2, n = other.shape
        if k1 != k2:
            raise ValueError(f"matmul shape mismatch {self.shape} @ {other.shape}")
        out = matmul(self._data, other._data, m, k1, n)
        tape, _ = self._tape_for(other)
        if tape is None:
            return CoreTensor(out, (m, n))
        return tape._new(out, (m, n), OP_MATMUL, (self, other), None)

    def gather_rows(self, indices):
        """Gather rows by index: ``out[i] = self[indices[i]]``.

        Only 2-d. ``indices`` is a list of ints in ``[0, rows)``.
        Backward scatter-adds into the parent rows, so a row used
        twice gets the sum of both grads — the tape half of what
        ``nn.Embedding`` needs (Day 16: the tape could not run an
        embedding lookup before this).
        """
        if len(self.shape) != 2:
            raise ValueError("gather_rows only supports 2-d CoreTensors")
        rows, cols = self.shape
        idxs = [int(i) for i in indices]
        for i in idxs:
            if not 0 <= i < rows:
                raise IndexError(f"gather_rows index {i} out of range "
                                 f"for {rows} rows")
        out = array("f", bytes(4 * len(idxs) * cols))
        for r, i in enumerate(idxs):
            start = i * cols
            for c in range(cols):
                out[r * cols + c] = self._data[start + c]
        if self._tape is None:
            return CoreTensor(out, (len(idxs), cols))
        self._tape._register(self)
        return self._tape._new(out, (len(idxs), cols), OP_GATHER,
                               (self,), tuple(idxs))

    def relu(self):
        out = array("f", bytes(4 * self.numel))
        mask = bytearray(self.numel)
        for i, v in enumerate(self._data):
            if v > 0.0:
                out[i] = v
                mask[i] = 1
        if self._tape is None:
            return CoreTensor(out, self.shape)
        self._tape._register(self)
        return self._tape._new(out, self.shape, OP_RELU, (self,), mask)

    def tanh(self):
        """Elementwise tanh. Backward reads the saved output values
        (``g * (1 - out**2)``) — the live output is immutable during
        backward, so no extra saved state is needed. What GELU is
        built from on the tape (see ``examples/bench_tape_transformer.py``).
        """
        # Day 25: one C call for the forward when built — the
        # Python list comp is the tape block's biggest remaining
        # Python forward cost after the Day 24 elementwise
        # forward (its backward is a separate loop, unchanged).
        if C_AVAILABLE:
            out = tanh_fwd_c(self._data, self.numel)
        else:
            out = array("f", [math.tanh(float(v)) for v in self._data])
        if self._tape is None:
            return CoreTensor(out, self.shape)
        self._tape._register(self)
        return self._tape._new(out, self.shape, OP_TANH, (self,), None)

    def gelu(self):
        """Exact-tanh GELU in one record: ``0.5*x*(1+tanh(u))``,
        ``u = c*(x+a*x^3)`` — the same formula (and constants) as
        ``nn.GELU``.

        The composed form (``_tape_gelu`` in
        ``examples/bench_tape_transformer.py``) is 9 records; the
        profile in ``examples/profile_tape_block.py`` measured it
        at 24.1% of a tape TransformerBlock step, so the fused
        record exists to remove that composition cost. Forward
        computes tanh(u) once per element and saves it; backward
        is the analytic derivative from the saved t and the live
        input.
        """
        if C_AVAILABLE:
            # Day 25: one C call for the forward (out + the saved
            # tanh, same kernel Tensor.gelu uses) — the Python loop
            # is the tape block's biggest remaining Python forward
            # branch (0.204 ms in isolation). Backward is unchanged
            # (it already uses gelu_grads_c since Day 22).
            out, t = gelu_fwd_c(self._data, self.numel)
        else:
            out = array("f", bytes(4 * self.numel))
            t = array("f", bytes(4 * self.numel))
            for i, v in enumerate(self._data):
                x = float(v)
                ti = math.tanh(_GELU_C * (x + _GELU_A * x * x * x))
                t[i] = ti
                out[i] = 0.5 * x * (1.0 + ti)
        if self._tape is None:
            return CoreTensor(out, self.shape)
        self._tape._register(self)
        return self._tape._new(out, self.shape, OP_GELU, (self,), t)

    def softmax(self, dim: int = -1):
        """Softmax along ``dim`` (default: last). Numerically stable
        (max-subtraction per slice). Backward is the softmax Jacobian
        per slice, ``grad_i = s_i * (g_i - sum_j g_j * s_j)`` — the
        slices ride in ``saved`` (the output values are read from the
        live output, as for tanh). Same slices and formula as
        ``Tensor.softmax``.
        """
        if len(self.shape) == 1:
            slices = [list(range(self.numel))]
        elif len(self.shape) == 2:
            rows, cols = self.shape
            d = dim % 2
            if d == 1:
                slices = [list(range(r * cols, (r + 1) * cols))
                          for r in range(rows)]
            else:
                slices = [[r * cols + c for r in range(rows)]
                          for c in range(cols)]
        else:
            raise ValueError("softmax only supports 1-d / 2-d CoreTensors")
        out = array("f", bytes(4 * self.numel))
        for sl in slices:
            m = max(float(self._data[i]) for i in sl)
            exps = [math.exp(float(self._data[i]) - m) for i in sl]
            total = sum(exps)
            for i, e in zip(sl, exps):
                out[i] = e / total
        if self._tape is None:
            return CoreTensor(out, self.shape)
        self._tape._register(self)
        return self._tape._new(out, self.shape, OP_SOFTMAX, (self,),
                               tuple(tuple(s) for s in slices))

    def layer_norm(self, eps: float = 1e-5):
        """LayerNorm over the last dim (per row for 2-d, whole tensor
        for 1-d): ``(x - mean) / sqrt(var + eps)`` per row. No
        learnable parameters here — the tape TransformerBlock uses
        it bare (gamma 1 / beta 0). Backward is the standard formula
        using the saved normalised values and per-row inverse std
        (same as ``Tensor.layer_norm``); the slices ride in ``saved``
        alongside them.
        """
        if len(self.shape) == 1:
            slices = [(0, self.numel)]
        elif len(self.shape) == 2:
            rows, cols = self.shape
            slices = [(r * cols, (r + 1) * cols) for r in range(rows)]
        else:
            raise ValueError("layer_norm only supports 1-d / 2-d "
                             "CoreTensors")
        out = array("f", bytes(4 * self.numel))
        x_hat = array("f", bytes(4 * self.numel))
        inv_std: list[float] = []
        for s, e in slices:
            n = e - s
            mean = sum(float(self._data[i]) for i in range(s, e)) / n
            var = sum((float(self._data[i]) - mean) ** 2
                      for i in range(s, e)) / n
            inv = 1.0 / math.sqrt(var + eps)
            inv_std.append(inv)
            for i in range(s, e):
                x_hat[i] = (float(self._data[i]) - mean) * inv
                out[i] = x_hat[i]
        if self._tape is None:
            return CoreTensor(out, self.shape)
        self._tape._register(self)
        return self._tape._new(out, self.shape, OP_LAYERNORM, (self,),
                               (x_hat, tuple(inv_std), tuple(slices)))

    @property
    def T(self):
        return self.transpose()

    def transpose(self):
        """Transpose a 2-d value: ``out[c, r] = self[r, c]``.

        Backward transposes the grad back. What splits attention
        scores into ``Q @ K.T`` on the tape (``Tensor.matmul_t``'s
        transpose-free trick has no tape equivalent yet — the
        transpose is a real op here, one record per call).
        """
        if len(self.shape) != 2:
            raise ValueError("transpose only supports 2-d CoreTensors")
        rows, cols = self.shape
        out = array("f", bytes(4 * rows * cols))
        for r in range(rows):
            for c in range(cols):
                out[c * rows + r] = self._data[r * cols + c]
        if self._tape is None:
            return CoreTensor(out, (cols, rows))
        self._tape._register(self)
        return self._tape._new(out, (cols, rows), OP_TRANSPOSE,
                               (self,), None)

    def sum(self):
        out = array("f", [sum(self._data)])
        if self._tape is None:
            return CoreTensor(out, ())
        self._tape._register(self)
        return self._tape._new(out, (), OP_SUM, (self,), None)

    def __repr__(self) -> str:
        return (f"CoreTensor(shape={self.shape}, data={self.tolist()}, "
                f"requires_grad={self.requires_grad})")


def fused_linear_relu(x, w, b):
    """Tape-aware fused linear+ReLU: ``relu(x @ W.T + b)`` in one pass.

    ``x`` is (batch, in_f), ``w`` is (out_f, in_f), ``b`` is (out_f,).
    Uses the C kernel when built, else the pure-Python fused kernel.
    """
    batch, in_f = x.shape
    out_f, w_in = w.shape
    if w_in != in_f:
        raise ValueError(f"fused_linear_relu shape mismatch {x.shape} "
                         f"with weight {w.shape}")
    if C_AVAILABLE:
        out, mask = fused_linear_relu_c(x._data, w._data, b._data,
                                        batch, in_f, out_f)
    else:
        out, mask = fused_linear_relu_raw(x._data, w._data, b._data,
                                          batch, in_f, out_f)
    tape = x._tape or w._tape or b._tape
    if tape is None:
        return CoreTensor(out, (batch, out_f))
    for t in (x, w, b):
        tape._register(t)
    return tape._new(out, (batch, out_f), OP_FUSED_LINEAR_RELU,
                     (x, w, b), mask)


# -- fused optimizer step ------------------------------------------------------

def fused_sgd_step_py(params, grads, lr: float, momentum: float = 0.0,
                      weight_decay: float = 0.0, state=None):
    """Pure-Python fused SGD step (the fallback; see ``fused_sgd_step``).

    ``params`` / ``grads`` are parallel lists of ``array('f')`` (a grad
    entry may be None to skip that param). ``state`` is a parallel list
    of velocity ``array('f')`` (or None entries); pass None to create it,
    and keep the returned list across steps. Per element, in one pass:
    ``g += wd * p; v = momentum * v + g; p -= lr * v`` (with momentum 0
    the velocity is skipped: ``p -= lr * g``). Matches ``optim.SGD``.
    Returns the (possibly newly created) momentum state list.
    """
    lr = float(lr)
    mo = float(momentum)
    wd = float(weight_decay)
    if state is None:
        state = [None] * len(params)
    for pi, (p, g) in enumerate(zip(params, grads)):
        if g is None:
            continue
        n = len(p)
        if mo:
            v = state[pi]
            if v is None:
                v = array("f", bytes(4 * n))
                state[pi] = v
            if wd:
                for i in range(n):
                    v[i] = mo * v[i] + g[i] + wd * p[i]
                    p[i] -= lr * v[i]
            else:
                for i in range(n):
                    v[i] = mo * v[i] + g[i]
                    p[i] -= lr * v[i]
        else:
            if wd:
                for i in range(n):
                    p[i] -= lr * (g[i] + wd * p[i])
            else:
                for i in range(n):
                    p[i] -= lr * g[i]
    return state


def fused_sgd_step_c(params, grads, lr: float, momentum: float = 0.0,
                     weight_decay: float = 0.0, state=None):
    """Fused SGD step via the C core (raises if the C core is not built).

    Same arguments, same in-place semantics and same return value as
    ``fused_sgd_step_py``: ``params`` / ``grads`` are parallel lists of
    ``array('f')`` (a grad entry may be None to skip that param), and
    ``state`` is the parallel velocity list, created on first use when
    momentum is on. The C kernel updates each param in place and only
    returns new velocity bytes when it had to create them.
    """
    if not C_AVAILABLE:
        raise RuntimeError("C core not built — run scripts/build_c.py, "
                           "or use fused_sgd_step_py instead")
    if state is None:
        state = [None] * len(params)
    for pi, (p, g) in enumerate(zip(params, grads)):
        if g is None:
            continue
        if len(p) != len(g):
            raise ValueError(f"param {pi}: {len(p)} params vs "
                             f"{len(g)} grads")
        v = state[pi] if momentum else None
        created = _C.fused_sgd(p, g, v, float(lr), float(momentum),
                               float(weight_decay))
        if created is not None:
            vel = array("f")
            vel.frombytes(created)
            state[pi] = vel
    return state


def fused_sgd_step(params, grads, lr: float, momentum: float = 0.0,
                   weight_decay: float = 0.0, state=None):
    """Fused SGD step: the C core when built, else the pure-Python loop.

    Same arguments, same in-place semantics and same return value as
    ``fused_sgd_step_py``; the C kernel (``fused_sgd_step_c``) is used
    per param when the C core is available.
    """
    if C_AVAILABLE:
        return fused_sgd_step_c(params, grads, lr, momentum, weight_decay,
                                state)
    return fused_sgd_step_py(params, grads, lr, momentum, weight_decay,
                             state)


__all__ = [
    "OP_NONE", "OP_ADD", "OP_MUL", "OP_MATMUL", "OP_RELU", "OP_SUM",
    "OP_FUSED_LINEAR_RELU", "OP_SUB", "OP_DIV", "OP_GATHER",
    "OP_SOFTMAX", "OP_LAYERNORM", "OP_TANH", "OP_TRANSPOSE", "OP_GELU",
    "OP_NAMES",
    "DEFAULT_BLOCK",
    "C_AVAILABLE", "c_available",
    "BufferPool", "Tape", "CoreTensor",
    "matmul_tiled", "matmul_tiled_into", "matmul_rows", "matmul_rows_into",
    "matmul_c", "matmul", "matmul_t_c", "matmul_fwd_c", "matmul_grads_c",
    "matmul_t_grads_c", "mul_grads_c", "mul_grads_broadcast_c",
    "gelu_grads_c", "gelu_fwd_c",
    "layer_norm_fwd_c", "layer_norm_grads_c",
    "softmax_grads_c", "softmax_fwd_c",
    "narrow_grad_c", "narrow_scatter_into_c",
    "tanh_fwd_c", "tanh_grads_c",
    "reduce_rows_c",
    "broadcast_op_c", "scalar_grad_c", "scalar_op_c",
    "accum_into_c",
    "fused_linear_relu_raw", "fused_linear_relu_c", "fused_linear_relu",
    "fused_sgd_step", "fused_sgd_step_py", "fused_sgd_step_c",
]
