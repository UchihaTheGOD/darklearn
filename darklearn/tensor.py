"""darklearn.tensor — minimal Tensor, pure Python stdlib only.

Storage is a flat ``array('f')`` in row-major order plus a ``shape`` tuple.
No numpy, no external dependency. Ops are deliberately small and correct;
speed comes from flat storage, tight loops, and (later) an optional C core.

Supported: 0-d scalars, 1-d vectors, 2-d matrices.
Elementwise ops support same-shape, scalar, and (m, n) + (n,) row broadcast.
"""

from __future__ import annotations

import math
import random
from array import array
from typing import Iterable, Sequence, Union

# The C matmul_t grads (Day 16): one C call for both grads of
# ``self @ other.T``. Imported like ``optim.py`` imports
# ``fused_sgd_step`` — ``darkcore`` does not import ``tensor``, so
# there is no cycle; if the C core is not built the Python loops in
# ``matmul_t._bw`` stay the path. Day 20 adds the same treatment
# for plain ``__matmul__`` (``matmul_fwd_c`` forward,
# ``matmul_grads_c`` backward) — the two plain-matmul sites in
# attention (SDPA's ``weights @ v``, the MHA out-projection) go
# through ``__matmul__``, so they get the C path with no nn.py
# change.
try:
    from .darkcore import C_AVAILABLE as _C_AVAILABLE
    from .darkcore import matmul_t_c as _matmul_t_c
    from .darkcore import matmul_fwd_c as _matmul_fwd_c
    from .darkcore import matmul_grads_c as _matmul_grads_c
    from .darkcore import matmul_t_grads_c as _matmul_t_grads_c
    from .darkcore import mul_grads_c as _mul_grads_c
    from .darkcore import mul_grads_broadcast_c as _mul_grads_broadcast_c
    from .darkcore import reduce_rows_c as _reduce_rows_c
    from .darkcore import broadcast_op_c as _broadcast_op_c
    from .darkcore import scalar_grad_c as _scalar_grad_c
    from .darkcore import scalar_op_c as _scalar_op_c
    from .darkcore import gelu_grads_c as _gelu_grads_c
    from .darkcore import gelu_fwd_c as _gelu_fwd_c
    from .darkcore import layer_norm_fwd_c as _layer_norm_fwd_c
    from .darkcore import layer_norm_grads_c as _layer_norm_grads_c
    from .darkcore import softmax_grads_c as _softmax_grads_c
    from .darkcore import softmax_fwd_c as _softmax_fwd_c
    from .darkcore import narrow_scatter_into_c as _narrow_scatter_into_c
    from .darkcore import narrow_fwd_c as _narrow_fwd_c
    from .darkcore import accum_into_c as _accum_into_c
    from .darkcore import sum_all_c as _sum_all_c
    from .darkcore import unary_fwd_c as _unary_fwd_c
    from .darkcore import unary_grads_c as _unary_grads_c
except Exception:  # pragma: no cover - C core missing / old build
    _C_AVAILABLE = False
    _matmul_t_c = None
    _matmul_fwd_c = None
    _matmul_grads_c = None
    _matmul_t_grads_c = None
    _mul_grads_c = None
    _mul_grads_broadcast_c = None
    _reduce_rows_c = None
    _broadcast_op_c = None
    _scalar_grad_c = None
    _scalar_op_c = None
    _gelu_grads_c = None
    _gelu_fwd_c = None
    _layer_norm_fwd_c = None
    _layer_norm_grads_c = None
    _softmax_grads_c = None
    _softmax_fwd_c = None
    _narrow_scatter_into_c = None
    _narrow_fwd_c = None
    _accum_into_c = None
    _sum_all_c = None
    _unary_fwd_c = None
    _unary_grads_c = None

# Exact-tanh GELU constants (Day 23): the same values as
# ``darkcore._GELU_C`` / ``_GELU_A`` and ``nn.GELU``. Defined here
# (not imported) so the pure-Python ``Tensor.gelu`` forward works
# with no C core built.
_GELU_A = 0.044715
_GELU_C = math.sqrt(2.0 / math.pi)

Number = Union[int, float]


def _noop_backward():
    """Shared no-op backward for grad Tensors built by ``_from_raw``.

    ``Tensor.__init__`` creates a fresh ``lambda: None`` per
    construction; the fast path reuses this one function instead.
    """
    return None


def _any_requires(parents) -> bool:
    """True when any parent Tensor requires grad (Day 31).

    Every op passes 1 or 2 parents (only ``cat`` passes more), so
    the common arities read the attribute directly instead of
    building a generator for ``any(getattr(...))`` — that genexpr
    was the forward profile's biggest single own-time on Day 30
    (0.095s over 39,447 ``_new_raw`` calls). Measured: 327 -> 122 ns
    for 1 parent, 388 -> 162 ns for 2 (helper call included).
    Parents are always Tensors (every ``_new``/``_new_raw`` caller
    passes ``(self,)`` / ``(self, other)`` / ``tuple(tensors)``),
    so no ``getattr`` default is needed; ``bool()`` keeps the
    return a real bool even if a user assigned a truthy value.
    """
    if len(parents) == 1:
        return bool(parents[0].requires_grad)
    if len(parents) == 2:
        return bool(parents[0].requires_grad
                    or parents[1].requires_grad)
    return any(p.requires_grad for p in parents)


def _numel(shape: Sequence[int]) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def _is_scalar(x) -> bool:
    """True for a Python number usable as a scalar operand (Day 15).

    ``bool`` is excluded on purpose: ``True`` is an ``int`` in Python,
    but treating it as the scalar 1.0 in the fast path would change
    what ``x + True`` builds (today it goes through ``_as_tensor``).
    """
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _flatten(data) -> tuple[list[float], tuple[int, ...]]:
    """Flatten nested lists / scalars into (flat_list, shape)."""
    if isinstance(data, (int, float)):
        return [float(data)], ()
    if isinstance(data, array):
        return [float(x) for x in data], None  # shape supplied by caller
    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            return [], (0,)
        if isinstance(data[0], (list, tuple)):
            # nested: assume rectangular
            rows = len(data)
            inner, inner_shape = _flatten(data[0])
            cols = len(inner)
            flat: list[float] = []
            for row in data:
                f, _ = _flatten(row)
                flat.extend(f)
            return flat, (rows,) + inner_shape
        return [float(x) for x in data], (len(data),)
    raise TypeError(f"cannot build Tensor from {type(data)}")


def _infer_shape(data) -> tuple[int, ...]:
    _, shape = _flatten(data)
    return shape  # type: ignore[return-value]


class Tensor:
    """A small autograd-capable tensor backed by ``array('f')``.

    Attributes:
        data: flat ``array('f')`` storage, row-major.
        shape: tuple of ints.
        requires_grad: whether to track ops for backward().
        grad: accumulated gradient Tensor (same shape) or None.
    """

    def __init__(self, data=None, shape=None, requires_grad: bool = False,
                 _prev=(), _op: str = "", _backward=None):
        if data is None:
            data = 0.0
        if isinstance(data, Tensor):
            # Copy in C: ``array("f", other._data)`` copies without a
            # Python-level float loop (the old ``list(...)`` + list
            # comp ran one per construction).
            self._data: array = array("f", data._data)
            inferred = data.shape
        elif isinstance(data, array):
            # Same: the constructor copies in C, no ``[float(x) ...]``.
            self._data = array("f", data)
            inferred = shape if shape is not None else (len(data),)
        elif isinstance(data, list):
            # Fast path (Day 17): a flat list of numbers goes straight
            # to the array constructor, which converts to float32 in C
            # — skipping ``_flatten``'s Python list comp. The audit
            # counted 93,588 ``_flatten`` calls per tiny-LM epoch
            # (93,135 top-level from ``__init__``), 2.7s under the
            # profiler. Nested lists raise TypeError from the
            # constructor and fall back to ``_flatten``, which also
            # keeps the old behaviour for non-numeric elements
            # (e.g. the string "1.5" still converts via ``float()``).
            try:
                self._data = array("f", data)
                inferred = shape if shape is not None else (len(data),)
            except TypeError:
                flat, inferred = _flatten(data)
                self._data = array("f", flat)
        else:
            flat, inferred = _flatten(data)
            self._data = array("f", flat)
        if shape is not None:
            shape_t = tuple(shape)
            if _numel(shape_t) != len(self._data):
                raise ValueError(
                    f"shape {shape_t} needs {_numel(shape_t)} elements, got {len(self._data)}")
            inferred = shape_t
        self.shape: tuple[int, ...] = tuple(inferred)
        self.requires_grad = bool(requires_grad)
        self.grad: Tensor | None = None
        self._grad_shared: bool = False  # Day 16: True when ``grad`` is
        # also referenced elsewhere (see ``_accum`` / ``_reduce_grad``).
        self._prev: tuple[Tensor, ...] = tuple(_prev)
        self._op = _op
        self._backward = _backward or (lambda: None)

    @classmethod
    def _from_raw(cls, data, shape) -> "Tensor":
        """Build a Tensor that takes ownership of a fresh ``array('f')``.

        Skips ``__init__``'s type dispatch, copying and validation:
        the caller guarantees ``data`` is a fresh ``array('f')`` no
        other node references (the C kernels return fresh arrays;
        the scalar closures pass a fresh ``array('f', ...)`` copy)
        and ``shape`` matches its length. A grad is a leaf value,
        never a graph node, so ``requires_grad`` is False and
        ``_prev`` is empty. Used by the C-path backward closures
        (matmul_t / mul / matmul grads) and the scalar closures,
        where Day 21's profile counted 27,738 + ~5,000 grad-Tensor
        constructions per tiny-LM epoch — the ``__init__`` overhead
        plus its ``array('f', data)`` copy is the whole cost there,
        since the array is already built. Never pass a live array
        (e.g. another Tensor's ``_data``): the Tensor would alias it
        and a later in-place accumulation would corrupt the owner.
        """
        obj = object.__new__(cls)
        obj._data = data
        obj.shape = tuple(shape)
        obj.requires_grad = False
        obj.grad = None
        obj._grad_shared = False
        obj._prev = ()
        obj._op = ""
        obj._backward = _noop_backward
        return obj

    # -- construction helpers -------------------------------------------------
    @classmethod
    def zeros(cls, shape, requires_grad: bool = False) -> "Tensor":
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        return cls([0.0] * _numel(shape), shape=shape, requires_grad=requires_grad)

    @classmethod
    def ones(cls, shape, requires_grad: bool = False) -> "Tensor":
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        return cls([1.0] * _numel(shape), shape=shape, requires_grad=requires_grad)

    @classmethod
    def randn(cls, shape, seed: int | None = None,
              requires_grad: bool = False) -> "Tensor":
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        rng = random.Random(seed)
        return cls([rng.gauss(0.0, 1.0) for _ in range(_numel(shape))],
                   shape=shape, requires_grad=requires_grad)

    @classmethod
    def rand(cls, shape, seed: int | None = None,
             requires_grad: bool = False) -> "Tensor":
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        rng = random.Random(seed)
        return cls([rng.random() for _ in range(_numel(shape))],
                   shape=shape, requires_grad=requires_grad)

    @classmethod
    def arange(cls, n: int) -> "Tensor":
        return cls([float(i) for i in range(n)], shape=(n,))

    # -- basic properties -----------------------------------------------------
    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        return _numel(self.shape)

    def tolist(self) -> list:
        """Return nested Python lists matching shape (flat list for 1-d)."""
        if self.shape == ():
            return float(self._data[0])
        if len(self.shape) == 1:
            return [float(x) for x in self._data]
        if len(self.shape) == 2:
            rows, cols = self.shape
            return [[float(self._data[r * cols + c]) for c in range(cols)]
                    for r in range(rows)]
        # generic fallback: flat list
        return [float(x) for x in self._data]

    def item(self) -> float:
        if self.numel != 1:
            raise ValueError(f"item() needs 1 element, got {self.numel}")
        return float(self._data[0])

    def detach(self) -> "Tensor":
        return Tensor(list(self._data), shape=self.shape, requires_grad=False)

    def zero_grad(self) -> None:
        self.grad = None
        self._grad_shared = False

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    def transpose(self) -> "Tensor":
        if len(self.shape) != 2:
            raise ValueError("transpose() only supports 2-d tensors on Day 1")
        rows, cols = self.shape
        out = [0.0] * (rows * cols)
        for r in range(rows):
            for c in range(cols):
                out[c * rows + r] = float(self._data[r * cols + c])
        result = Tensor(out, shape=(cols, rows),
                        requires_grad=self.requires_grad,
                        _prev=(self,), _op="transpose")

        def _bw():
            if self.requires_grad and result.grad is not None:
                g = result.grad
                # grad of transpose is transpose of grad
                grow, gcol = g.shape
                back = [0.0] * (rows * cols)
                for r in range(grow):
                    for c in range(gcol):
                        back[c * grow + r] = float(g._data[r * gcol + c])
                self._accum(Tensor(back, shape=self.shape))
        result._backward = _bw
        return result

    # -- internal helpers -----------------------------------------------------
    def _accum(self, grad: "Tensor", _shared: bool = False) -> None:
        """Accumulate ``grad`` into ``self.grad``.

        Takes ownership of ``grad`` on the first call: the Tensor is
        stored as-is, with no ``detach()`` copy. That is safe because
        every caller passes a freshly built Tensor that no other node
        references — each backward closure builds a new ``Tensor(...)``
        for its grad, and ``_reduce_grad`` returns a fresh detach copy
        for the same-shape case. (Day 14 audit: the detach copy was
        52,890 of 195,708 Tensor constructions per epoch, 27%.)

        Day 16 — shared ownership + copy-on-write: ``_reduce_grad``
        now returns the upstream grad itself instead of a detach
        copy when the shapes already match (that copy was the top
        audit site: ``detach:reduce_grad(__add__)`` 15,978/epoch),
        so several parents can share one grad object. Callers that
        hand over such a shared grad pass ``_shared=True``; the
        flag is remembered in ``_grad_shared``, and the *second*
        accumulation into this node copies the stored grad first —
        so a later in-place ``+=`` can never rewrite a grad another
        node is still reading. The Day 14 aliasing rule survives:
        ``c = a + b`` then ``d = a * 2`` still gives ``a.grad == 3``
        (1 via ``c`` + 2 via ``d``) while ``c.grad`` stays 1 — the
        copy-on-write is what keeps that value correct (pinned by
        ``test_day16.py``).
        """
        if self.grad is None:
            self.grad = grad
            self._grad_shared = bool(_shared)
        else:
            assert self.grad.shape == grad.shape, \
                f"grad shape mismatch {self.grad.shape} vs {grad.shape}"
            if self._grad_shared:
                # Copy-on-write: someone else still references the
                # stored grad (an op output's ``.grad``, or a sibling
                # parent's ``.grad``) — copy before mutating it.
                # Day 21: the copy is a C memcpy (``array('f', ...)``)
                # plus the fast constructor, not ``list(...)`` +
                # ``__init__``.
                self.grad = Tensor._from_raw(
                    array("f", self.grad._data), self.grad.shape)
                self._grad_shared = False
            if _C_AVAILABLE:
                # Day 19: the in-place loop goes through the C
                # kernel when built (same values, bit-for-bit —
                # double add, float32 store, like the Python loop
                # below). Both grads are always ``array('f')``.
                _accum_into_c(self.grad._data, grad._data)
            else:
                for i in range(self.grad.numel):
                    self.grad._data[i] += grad._data[i]

    def _new(self, flat, shape, parents, op, backward_fn) -> "Tensor":
        if isinstance(flat, array):
            # Day 28: a C kernel already returned a fresh array('f')
            # (every C-kernel wrapper returns one) — take ownership
            # of it via _new_raw instead of copying it a second time
            # through __init__ (the Day 27 profile: _new is 0.297s
            # cumulative over 33,015 calls/epoch, and the isolated
            # _new(list, 128) is 5.8 us/call vs 1.1 us for _new_raw
            # on the same array). The caller guarantees the array is
            # fresh; never pass a live array another Tensor
            # references (see _from_raw). Lists take the old path.
            return self._new_raw(flat, shape, parents, op, backward_fn)
        requires = _any_requires(parents)
        out = Tensor(flat, shape=shape, requires_grad=requires,
                     _prev=tuple(parents), _op=op)
        out._backward = backward_fn
        return out

    def _new_raw(self, data, shape, parents, op, backward_fn) -> "Tensor":
        """``_new`` for a fresh ``array('f')`` the caller owns (a C
        kernel result): takes ownership of the array instead of
        ``__init__``'s dispatch + copy, and records the graph node.
        Day 27: ``narrow``'s forward is 6,432 constructions/epoch
        and the copy was part of its 0.376s. Never pass a live array
        another Tensor references (see ``_from_raw``).

        Day 31: built directly instead of via ``_from_raw`` —
        ``_from_raw`` wrote the leaf defaults (requires_grad=False,
        _prev=(), _op="", _backward=_noop_backward) and this method
        then overwrote all four, so half the attribute writes were
        thrown away on the forward path's hottest constructor
        (39,447 calls/epoch). Writing each attribute once:
        939 -> ~760 ns/call measured (with Day 31 slice 1's
        ``_any_requires``; the pre-Day-31 form was 1,252 ns).
        ``_from_raw`` itself stays for grad leaves, where the
        defaults are the final values."""
        out = object.__new__(Tensor)
        out._data = data
        out.shape = tuple(shape)
        out.requires_grad = _any_requires(parents)
        out.grad = None
        out._grad_shared = False
        out._prev = tuple(parents)
        out._op = op
        out._backward = backward_fn
        return out

    @staticmethod
    def _as_tensor(x) -> "Tensor":
        if isinstance(x, Tensor):
            return x
        return Tensor(x)

    def _broadcast_add(self, other: "Tensor"):
        """Return (a_flat, b_flat_expanded, out_shape) for add/sub."""
        a, b = self, other
        if a.shape == b.shape:
            return list(a._data), list(b._data), a.shape
        if b.shape == ():
            return list(a._data), [float(b._data[0])] * a.numel, a.shape
        if a.shape == ():
            return [float(a._data[0])] * b.numel, list(b._data), b.shape
        # (m, n) + (n,) row broadcast
        if len(a.shape) == 2 and len(b.shape) == 1 and a.shape[1] == b.shape[0]:
            rows, cols = a.shape
            b_exp = [float(b._data[c]) for _ in range(rows) for c in range(cols)]
            return list(a._data), b_exp, a.shape
        if len(b.shape) == 2 and len(a.shape) == 1 and b.shape[1] == a.shape[0]:
            rows, cols = b.shape
            a_exp = [float(a._data[c]) for _ in range(rows) for c in range(cols)]
            return a_exp, list(b._data), b.shape
        raise ValueError(f"cannot broadcast {a.shape} and {b.shape}")

    # -- elementwise ops ------------------------------------------------------
    # Scalar fast path (Day 15): a Python number as the other operand used
    # to go through ``_as_tensor`` (a throwaway Tensor per op — 4,926 of
    # them per tiny-LM epoch) plus a broadcast-expansion list. The scalar
    # path works on ``self._data`` directly, keeps only ``self`` as a
    # parent (a scalar needs no grad), and records the op as
    # ``"<op>_scalar"`` so the audit can verify the path is taken.
    # Backward needs no broadcast reduction — ``out.shape == self.shape``
    # always — so the grad is built straight from ``out.grad`` (copied
    # into a fresh Tensor, the same aliasing safety ``_reduce_grad``'s
    # detach copy gives; see ``_accum``'s docstring, Day 14).
    def __add__(self, other):
        if _is_scalar(other):
            s = float(other)
            if _C_AVAILABLE:
                # Day 28: same scalar_op_c treatment as mul_scalar
                # (s stays a double — the broadcast kernel would
                # round it to float32 first, a 1-ulp difference
                # for a non-exact scalar).
                out_flat = _scalar_op_c(self._data, s, self.numel, 0)
            else:
                out_flat = [a + s for a in self._data]
            out = self._new(out_flat, self.shape, (self,), "add_scalar",
                            lambda: None)

            def _bw():
                if out.grad is not None and self.requires_grad:
                    # Day 21: the grad is a C copy of out.grad (the
                    # same aliasing safety as the old ``list(...)``
                    # copy) wrapped by the fast constructor.
                    self._accum(Tensor._from_raw(
                        array("f", out.grad._data), self.shape))
            out._backward = _bw
            return out
        other = self._as_tensor(other)
        if _C_AVAILABLE and self.shape == other.shape:
            # Day 23: same-shape add in one C call (rows=1) — no
            # list copies from _broadcast_add, no zip list comp.
            out_flat = _broadcast_op_c(self._data, other._data, 1,
                                       self.numel, 0)
            shape = self.shape
        elif (_C_AVAILABLE and other.shape == ()):
            # Day 29: the 0-d-operand case — one C call with cols=1
            # (the kernel reads b[0] for every element). This was
            # the only Python path left in add/sub (Day 29 profile:
            # 804 calls / 41.42 ms per epoch, 41.2% of add/sub time
            # — CrossEntropyLoss's ``row - Tensor([m])``). The
            # operand is a float32 Tensor, not a Python scalar, so
            # there is no 1-ulp issue: both paths compute
            # float32(a) OP float32(b) in double and store float32
            # (Day 28's warning was about a double scalar rounded
            # to float32 first). Backward only reduces the grad,
            # so skipping _broadcast_add is safe (Day 23 reasoning).
            out_flat = _broadcast_op_c(self._data, other._data,
                                       self.numel, 1, 0)
            shape = self.shape
        elif (_C_AVAILABLE and self.shape == ()):
            # Day 29: the reversed 0-d case — add commutes, so the
            # operands swap into the kernel's (matrix, row) order.
            out_flat = _broadcast_op_c(other._data, self._data,
                                       other.numel, 1, 0)
            shape = other.shape
        elif (_C_AVAILABLE and len(self.shape) == 2
                and len(other.shape) == 1
                and self.shape[1] == other.shape[0]):
            # Day 23: the (m, n) + (n,) bias-add case — one C call
            # replaces the row-expansion list in _broadcast_add plus
            # the zip list comp (Day 22's profile: _broadcast_add
            # 0.554s own over 16,029 calls/epoch, the forward
            # phase's top sink). Backward never needs the expanded
            # lists (it reduces the grad only), so skipping
            # _broadcast_add is safe here. The (n,) + (m, n)
            # orientation and the 0-d case keep the Python path.
            rows, cols = self.shape
            out_flat = _broadcast_op_c(self._data, other._data, rows,
                                       cols, 0)
            shape = self.shape
        else:
            a_flat, b_flat, shape = self._broadcast_add(other)
            out_flat = [a + b for a, b in zip(a_flat, b_flat)]
        out = self._new(out_flat, shape, (self, other), "add", lambda: None)

        def _bw():
            if out.grad is None:
                return
            g = out.grad
            # Day 32: inline _reduce_grad's same-shape identity —
            # 18,792 of its 26,028 calls/epoch are that case
            # (profile_reduce_grad.py), each paying a method call
            # to return g itself. The broadcast cases still go
            # through _reduce_grad; _shared=True either way (g is
            # out.grad, and a reduced grad is fresh but marking it
            # shared only costs a copy-on-write copy later, as
            # before — values are unchanged).
            if self.requires_grad:
                self._accum(g if self.shape == shape else
                            self._reduce_grad(g, self.shape),
                            _shared=True)
            if other.requires_grad:
                other._accum(g if other.shape == shape else
                             self._reduce_grad(g, other.shape),
                             _shared=True)
        out._backward = _bw
        return out

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if _is_scalar(other):
            s = float(other)
            if _C_AVAILABLE:
                # Day 28: same scalar_op_c treatment as mul_scalar
                # (s stays a double — see __add__).
                out_flat = _scalar_op_c(self._data, s, self.numel, 1)
            else:
                out_flat = [a - s for a in self._data]
            out = self._new(out_flat, self.shape, (self,), "sub_scalar",
                            lambda: None)

            def _bw():
                if out.grad is not None and self.requires_grad:
                    self._accum(Tensor._from_raw(
                        array("f", out.grad._data), self.shape))
            out._backward = _bw
            return out
        other = self._as_tensor(other)
        if _C_AVAILABLE and self.shape == other.shape:
            # Day 23: same-shape sub in one C call (rows=1), same
            # reasoning as __add__.
            out_flat = _broadcast_op_c(self._data, other._data, 1,
                                       self.numel, 1)
            shape = self.shape
        elif (_C_AVAILABLE and other.shape == ()):
            # Day 29: the 0-d-operand case — one C call with cols=1
            # (same reasoning as __add__'s branch above). This is
            # the CrossEntropyLoss path (``row - Tensor([m])`` and
            # ``shifted - log_sum``): 804 calls/epoch, the whole
            # remaining ``op:sub`` site. The reversed 0-d case
            # (``() - vector``) keeps the Python path — sub does
            # not commute, and the kernel's operand order is fixed.
            out_flat = _broadcast_op_c(self._data, other._data,
                                       self.numel, 1, 1)
            shape = self.shape
        elif (_C_AVAILABLE and len(self.shape) == 2
                and len(other.shape) == 1
                and self.shape[1] == other.shape[0]):
            # Day 23: the (m, n) - (n,) case — one C call, same
            # reasoning as __add__.
            rows, cols = self.shape
            out_flat = _broadcast_op_c(self._data, other._data, rows,
                                       cols, 1)
            shape = self.shape
        else:
            a_flat, b_flat, shape = self._broadcast_add(other)
            out_flat = [a - b for a, b in zip(a_flat, b_flat)]
        out = self._new(out_flat, shape, (self, other), "sub", lambda: None)

        def _bw():
            if out.grad is None:
                return
            g = out.grad
            # Day 32: same inlined same-shape identity as __add__.
            if self.requires_grad:
                self._accum(g if self.shape == shape else
                            self._reduce_grad(g, self.shape),
                            _shared=True)
            if other.requires_grad:
                # grad of -b
                reduced = g if other.shape == shape else \
                    self._reduce_grad(g, other.shape)
                neg = Tensor._from_raw(
                    array("f", [-float(x) for x in reduced._data]),
                    other.shape)
                other._accum(neg)
        out._backward = _bw
        return out

    def __rsub__(self, other):
        if _is_scalar(other):
            # scalar - tensor: forward ``s - a``, backward grad is ``-g``.
            s = float(other)
            out_flat = [s - a for a in self._data]
            out = self._new(out_flat, self.shape, (self,), "sub_scalar",
                            lambda: None)

            def _bw():
                if out.grad is not None and self.requires_grad:
                    self._accum(Tensor._from_raw(
                        array("f", [-float(gv) for gv in out.grad._data]),
                        self.shape))
            out._backward = _bw
            return out
        return self._as_tensor(other).__sub__(self)

    def __mul__(self, other):
        if _is_scalar(other):
            s = float(other)
            if _C_AVAILABLE:
                # Day 28: scalar mul forward in one C call — via
                # scalar_op_c, which takes s as a double. The first
                # version reused broadcast_op_c (rows=n, cols=1),
                # but that reads s from a float32 buffer, rounding
                # it first: for SDPA's 1/sqrt(8) the forward
                # differed by 1 ulp and moved train_tiny_lm's
                # epoch 1 (10.1170 -> 10.1171) and its stopping
                # epoch (12 -> 17). The Day 28 profile: scalar mul
                # is 1,608 calls / 19.92 ms per epoch, all in the
                # list comp below. Division keeps the Python path
                # (see __truediv__: C would return inf on div by
                # zero).
                out_flat = _scalar_op_c(self._data, s, self.numel, 2)
            else:
                out_flat = [a * s for a in self._data]
            out = self._new(out_flat, self.shape, (self,), "mul_scalar",
                            lambda: None)

            def _bw():
                if out.grad is not None and self.requires_grad:
                    if _C_AVAILABLE:
                        # Day 23: one C call for the scalar-mul grad
                        # (Day 22's profile: this list comp was the
                        # backward phase's top sink, 0.191s own over
                        # 4,020 calls/epoch).
                        raw = _scalar_grad_c(out.grad._data, s,
                                             self.numel, 0)
                    else:
                        raw = array("f", [float(gv) * s
                                          for gv in out.grad._data])
                    self._accum(Tensor._from_raw(raw, self.shape))
            out._backward = _bw
            return out
        other = self._as_tensor(other)
        if _C_AVAILABLE and self.shape == other.shape:
            # Day 28: same-shape mul forward in one C call (rows=1)
            # — and the _broadcast_add lists are no longer built
            # first (they were two throwaway list copies per call).
            # The C backward below reads the raw arrays, and the
            # Python fallback computes the lists lazily (see _bw).
            out_flat = _broadcast_op_c(self._data, other._data, 1,
                                       self.numel, 2)
            shape = self.shape
        elif (_C_AVAILABLE and len(self.shape) == 2
                and len(other.shape) == 1
                and self.shape[1] == other.shape[0]):
            # Day 28: the (m, n) * (n,) broadcast forward in one C
            # call — the Day 28 profile made this the top mul cost
            # (1,608 calls / 68.43 ms per epoch, 71.2% of mul
            # time): the row-expansion lists + the zip list comp
            # are gone. The backward already had its C kernel
            # (Day 24); the Python fallback computes the lists
            # lazily (see _bw).
            rows, cols = self.shape
            out_flat = _broadcast_op_c(self._data, other._data, rows,
                                       cols, 2)
            shape = self.shape
        elif (_C_AVAILABLE and len(other.shape) == 2
                and len(self.shape) == 1
                and other.shape[1] == self.shape[0]):
            # Day 28: the reversed (n,) * (m, n) forward — mul
            # commutes, so the operands swap into the kernel's
            # (matrix, row) order. The backward keeps the Python
            # path (Day 24), which computes its lists lazily.
            rows, cols = other.shape
            out_flat = _broadcast_op_c(other._data, self._data, rows,
                                       cols, 2)
            shape = other.shape
        else:
            a_flat, b_flat, shape = self._broadcast_add(other)
            out_flat = [a * b for a, b in zip(a_flat, b_flat)]
        out = self._new(out_flat, shape, (self, other), "mul", lambda: None)

        def _bw():
            if out.grad is None:
                return
            g = out.grad
            if _C_AVAILABLE and self.shape == other.shape:
                # Day 19: one C call for both grads (grad_a = G * B,
                # grad_b = G * A) — the Day 18 profile made this
                # backward the top cProfile sink of a tiny-LM epoch
                # (1.80s own over 3,216 calls, the two Python list
                # comps). The operands' raw arrays are the same
                # values the broadcast lists hold when the shapes
                # already match, so no expansion list is built.
                # The broadcast cases keep the Python path below.
                ga_raw, gb_raw = _mul_grads_c(
                    g._data, self._data, other._data, out.numel)
                if self.requires_grad:
                    # Day 21: the C arrays are fresh — _from_raw
                    # takes ownership, no copy, no __init__ overhead.
                    # Day 32: ga/gb are fresh and already in
                    # target shape, so _reduce_grad was an identity
                    # call and _shared=True only forced a
                    # copy-on-write copy on the next accumulation.
                    self._accum(Tensor._from_raw(ga_raw, self.shape))
                if other.requires_grad:
                    other._accum(Tensor._from_raw(gb_raw, other.shape))
                return
            if (_C_AVAILABLE and len(self.shape) == 2
                    and len(other.shape) == 1
                    and self.shape[1] == other.shape[0]):
                # Day 24: one C call for both grads of the (m, n) *
                # (n,) broadcast — the LayerNorm gamma case. The
                # mul-site profile (see examples/profile_backward.py)
                # found 1,608 of the epoch's 2,010 muls are this
                # case, and the same-shape kernel above does not
                # cover them: their backward ran two Python list
                # comps over expanded lists plus a row reduction.
                # grad_a is (m, n), grad_b is the (n,) column sums.
                # The C arrays are fresh — _from_raw takes
                # ownership, no copy, no __init__ overhead. The
                # reversed (n,) * (m, n) case keeps the Python
                # path below.
                rows, cols = self.shape
                ga_raw, gb_raw = _mul_grads_broadcast_c(
                    g._data, self._data, other._data, rows, cols)
                if self.requires_grad:
                    # Day 32: fresh, already target-shape (see the
                    # same-shape mul branch above).
                    self._accum(Tensor._from_raw(ga_raw, self.shape))
                if other.requires_grad:
                    other._accum(Tensor._from_raw(gb_raw, other.shape))
                return
            # Day 28: the expansion lists are built here, lazily —
            # the forward no longer builds them on the C paths, and
            # a bench may toggle _C_AVAILABLE off between forward
            # and backward, so the fallback must not assume they
            # exist. (When C was off at forward time the lists were
            # built there too; rebuilding them here costs one extra
            # pass only on the no-C path.)
            a_flat, b_flat, _ = self._broadcast_add(other)
            if self.requires_grad:
                # Day 21: same fast constructor as the C path — the
                # list comp still builds the values, __init__ is skipped.
                ga = Tensor._from_raw(
                    array("f", [float(gv) * bv
                                for gv, bv in zip(g._data, b_flat)]),
                    shape)
                self._accum(self._reduce_grad(ga, self.shape), _shared=True)
            if other.requires_grad:
                gb = Tensor._from_raw(
                    array("f", [float(gv) * av
                                for gv, av in zip(g._data, a_flat)]),
                    shape)
                other._accum(self._reduce_grad(gb, other.shape), _shared=True)
        out._backward = _bw
        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if _is_scalar(other):
            s = float(other)
            out_flat = [a / s for a in self._data]
            # Day 29: array straight to _new (same treatment as exp).
            out = self._new(array("f", out_flat), self.shape, (self,),
                            "div_scalar", lambda: None)

            def _bw():
                if out.grad is not None and self.requires_grad:
                    if _C_AVAILABLE and s != 0.0:
                        # Day 23: one C call for the scalar-div grad.
                        # s == 0.0 keeps the Python path on purpose:
                        # Python float division by zero raises
                        # ZeroDivisionError, the C kernel would
                        # return inf.
                        raw = _scalar_grad_c(out.grad._data, s,
                                             self.numel, 1)
                    else:
                        raw = array("f", [float(gv) / s
                                          for gv in out.grad._data])
                    self._accum(Tensor._from_raw(raw, self.shape))
            out._backward = _bw
            return out
        other = self._as_tensor(other)
        a_flat, b_flat, shape = self._broadcast_add(other)
        out_flat = [a / b for a, b in zip(a_flat, b_flat)]
        # Day 29: array straight to _new (same treatment as exp).
        out = self._new(array("f", out_flat), shape, (self, other),
                        "div", lambda: None)

        def _bw():
            if out.grad is None:
                return
            g = out.grad
            if self.requires_grad:
                # Day 21: same fast constructor as the C path.
                ga = Tensor._from_raw(
                    array("f", [float(gv) / bv
                                for gv, bv in zip(g._data, b_flat)]),
                    shape)
                self._accum(self._reduce_grad(ga, self.shape), _shared=True)
            if other.requires_grad:
                gb = Tensor._from_raw(
                    array("f", [-float(gv) * av / (bv * bv)
                                for gv, av, bv in
                                zip(g._data, a_flat, b_flat)]),
                    shape)
                other._accum(self._reduce_grad(gb, other.shape), _shared=True)
        out._backward = _bw
        return out

    def __neg__(self):
        # Day 30: one C call for the forward when built (op 2) —
        # the Python list comp stays as the fallback (Day 29
        # already routed the array straight to _new). The backward
        # passes the grad itself as the ignored ``v`` (op 2 never
        # reads it).
        if _C_AVAILABLE:
            out_flat = _unary_fwd_c(self._data, self.numel, 2)
        else:
            out_flat = array("f", [-float(x) for x in self._data])
        out = self._new(out_flat, self.shape, (self,), "neg", lambda: None)

        def _bw():
            if out.grad is not None and self.requires_grad:
                if _C_AVAILABLE:
                    grad = Tensor._from_raw(
                        _unary_grads_c(out.grad._data, out.grad._data,
                                       self.numel, 2),
                        self.shape)
                else:
                    grad = Tensor._from_raw(
                        array("f", [-float(x) for x in out.grad._data]),
                        self.shape)
                self._accum(grad)
        out._backward = _bw
        return out

    def _reduce_grad(self, grad: "Tensor", target_shape) -> "Tensor":
        """Reduce a broadcast grad back to target_shape.

        Same shape: returns ``grad`` itself, no copy (Day 16). The
        caller must pass it to ``_accum`` with ``_shared=True`` —
        the grad is also the op output's ``.grad`` (and possibly a
        sibling parent's), so ``_accum``'s copy-on-write protects
        it on a second accumulation. Broadcast reductions still
        build a fresh Tensor, which no one else references.
        """
        if grad.shape == target_shape:
            return grad
        if target_shape == ():
            if _C_AVAILABLE:
                # Day 27: Neumaier C sum (matches sum() exactly)
                # + _from_raw — this branch was 0.025 ms/call, the
                # priciest _reduce_grad case, and one of 7,236
                # grad-Tensor __init__ calls per epoch.
                return Tensor._from_raw(
                    array("f", [_sum_all_c(grad._data, grad.numel)]),
                    ())
            return Tensor([sum(float(x) for x in grad._data)], shape=())
        if len(grad.shape) == 2 and len(target_shape) == 1 \
                and grad.shape[1] == target_shape[0]:
            # The cols check matters since Day 27: _from_raw skips
            # __init__'s shape validation, which used to be what
            # rejected a (2, 2) -> (3,) reduction (test_day21).
            rows, cols = grad.shape
            if _C_AVAILABLE:
                # Day 21: one C call for the column sums (double
                # accumulation in row order, float32 store — the
                # same rounding as the Python loop below). The
                # profile made this branch the cost inside
                # _reduce_grad (0.339s of 29,244 calls per epoch,
                # 8,442 row-reductions, dominant shape (8, 16)).
                # Day 27: _from_raw takes ownership of the fresh C
                # array — __init__ was copying it again (6,834
                # constructions/epoch in this branch alone).
                return Tensor._from_raw(
                    _reduce_rows_c(grad._data, rows, cols),
                    target_shape)
            summed = [0.0] * cols
            for r in range(rows):
                for c in range(cols):
                    summed[c] += float(grad._data[r * cols + c])
            return Tensor(summed, shape=target_shape)
        raise ValueError(f"cannot reduce grad {grad.shape} to {target_shape}")

    # -- matmul ---------------------------------------------------------------
    def __matmul__(self, other):
        other = self._as_tensor(other)
        if len(self.shape) != 2 or len(other.shape) != 2:
            raise ValueError("matmul only supports 2-d tensors on Day 1")
        m, k1 = self.shape
        k2, n = other.shape
        if k1 != k2:
            raise ValueError(f"matmul shape mismatch {self.shape} @ {other.shape}")
        if _C_AVAILABLE:
            # Day 20: one C call for the forward (A @ B, double
            # accumulation in k order — matches the Python loops
            # below to float32 rounding). The loops stay as the
            # fallback when the C core is not built. This is the
            # forward of the two plain-matmul sites the Day 19
            # profile made the epoch's top sink: SDPA's
            # ``weights @ v`` and the MHA out-projection's
            # ``head @ W_out-block`` — both go through here, so
            # both get the C path with no change to nn.py.
            out_flat = _matmul_fwd_c(self._data, other._data, m, k1, n)
        else:
            out_flat = [0.0] * (m * n)
            for i in range(m):
                for j in range(n):
                    s = 0.0
                    for k in range(k1):
                        s += float(self._data[i * k1 + k]) * float(other._data[k * n + j])
                    out_flat[i * n + j] = s
        out = self._new(out_flat, (m, n), (self, other), "matmul", lambda: None)

        def _bw():
            if out.grad is None:
                return
            g = out.grad  # (m, n)
            if _C_AVAILABLE and (self.requires_grad or other.requires_grad):
                # Day 20: one C call for both grads (grad_A = G @ B.T,
                # grad_B = A.T @ G), double accumulation stored as
                # float32 — matches the Python loops below to float32
                # rounding. The loops stay as the fallback when the
                # C core is not built.
                ga_raw, gb_raw = _matmul_grads_c(
                    g._data, self._data, other._data, m, k1, n)
                if self.requires_grad:
                    # Day 21: fresh C arrays — _from_raw takes
                    # ownership, no copy, no __init__ overhead.
                    self._accum(Tensor._from_raw(ga_raw, self.shape))
                if other.requires_grad:
                    other._accum(Tensor._from_raw(gb_raw, other.shape))
                return
            if self.requires_grad:
                # grad_A = G @ B.T  (m, n) @ (n, k) -> (m, k)
                ga = [0.0] * (m * k1)
                for i in range(m):
                    for k in range(k1):
                        s = 0.0
                        for j in range(n):
                            s += float(g._data[i * n + j]) * float(other._data[k * n + j])
                        ga[i * k1 + k] = s
                self._accum(Tensor(ga, shape=self.shape))
            if other.requires_grad:
                # grad_B = A.T @ G  (k, m) @ (m, n) -> (k, n)
                gb = [0.0] * (k2 * n)
                for k in range(k2):
                    for j in range(n):
                        s = 0.0
                        for i in range(m):
                            s += float(self._data[i * k1 + k]) * float(g._data[i * n + j])
                        gb[k * n + j] = s
                other._accum(Tensor(gb, shape=other.shape))
        out._backward = _bw
        return out

    def matmul_t(self, other) -> "Tensor":
        """``self @ other.T`` without materialising the transpose (Day 15).

        ``self`` is (m, k), ``other`` is (n, k); the result is (m, n)
        with ``out[i, j] = sum_k self[i, k] * other[j, k]``. The inner
        loop reads both operands row-major, so no transposed copy is
        built: the audit counted 6,030 forward ``transpose()`` calls
        per tiny-LM epoch (4,422 from ``Linear.forward``, 1,608 from
        scaled dot-product attention) plus 6,030 more in their
        backward closures, and this removes all of them at the two
        call sites that produce them. Backward uses the same
        index-arithmetic style as ``__matmul__._bw`` — ``grad_A =
        G @ B`` and ``grad_B = G.T @ A`` — computed directly from the
        saved operands, again with no transpose Tensor.
        """
        other = self._as_tensor(other)
        if len(self.shape) != 2 or len(other.shape) != 2:
            raise ValueError("matmul_t only supports 2-d tensors")
        m, k1 = self.shape
        n, k2 = other.shape
        if k1 != k2:
            raise ValueError(
                f"matmul_t shape mismatch {self.shape} @ {other.shape}.T")
        if _C_AVAILABLE:
            # Day 17: one C call for the forward (A @ B.T, double
            # accumulation in k order — matches the Python loops
            # below to float32 rounding). The loops stay as the
            # fallback when the C core is not built.
            out_flat = _matmul_t_c(self._data, other._data, m, k1, n)
        else:
            out_flat = [0.0] * (m * n)
            for i in range(m):
                for j in range(n):
                    s = 0.0
                    for k in range(k1):
                        s += (float(self._data[i * k1 + k])
                              * float(other._data[j * k1 + k]))
                    out_flat[i * n + j] = s
        out = self._new(out_flat, (m, n), (self, other), "matmul_t",
                        lambda: None)

        def _bw():
            if out.grad is None:
                return
            g = out.grad  # (m, n)
            if _C_AVAILABLE and (self.requires_grad or other.requires_grad):
                # Day 16: one C call for both grads (grad_A = G @ B,
                # grad_B = G.T @ A), double accumulation stored as
                # float32 — matches the Python loops below to float32
                # rounding. The loops stay as the fallback when the
                # C core is not built.
                ga_raw, gb_raw = _matmul_t_grads_c(
                    g._data, self._data, other._data, m, k1, n)
                if self.requires_grad:
                    # Day 21: fresh C arrays — _from_raw takes
                    # ownership, no copy, no __init__ overhead.
                    self._accum(Tensor._from_raw(ga_raw, self.shape))
                if other.requires_grad:
                    other._accum(Tensor._from_raw(gb_raw, other.shape))
                return
            if self.requires_grad:
                # grad_A = G @ B  (m, n) @ (n, k) -> (m, k)
                ga = [0.0] * (m * k1)
                for i in range(m):
                    for k in range(k1):
                        s = 0.0
                        for j in range(n):
                            s += (float(g._data[i * n + j])
                                  * float(other._data[j * k1 + k]))
                        ga[i * k1 + k] = s
                self._accum(Tensor(ga, shape=self.shape))
            if other.requires_grad:
                # grad_B = G.T @ A  (n, m) @ (m, k) -> (n, k)
                gb = [0.0] * (n * k2)
                for j in range(n):
                    for k in range(k2):
                        s = 0.0
                        for i in range(m):
                            s += (float(g._data[i * n + j])
                                  * float(self._data[i * k1 + k]))
                        gb[j * k2 + k] = s
                other._accum(Tensor(gb, shape=other.shape))
        out._backward = _bw
        return out

    # -- activations / reductions --------------------------------------------
    def relu(self) -> "Tensor":
        out_flat = [x if x > 0.0 else 0.0 for x in self._data]
        out = self._new(out_flat, self.shape, (self,), "relu", lambda: None)

        def _bw():
            if out.grad is not None and self.requires_grad:
                g = [float(gv) if xv > 0.0 else 0.0
                     for gv, xv in zip(out.grad._data, self._data)]
                self._accum(Tensor(g, shape=self.shape))
        out._backward = _bw
        return out

    def gelu(self) -> "Tensor":
        """Fused exact-tanh GELU in one graph node.

        ``gelu(x) = 0.5 * x * (1 + tanh(c * (x + a * x^3)))`` with
        ``c = sqrt(2/pi)``, ``a = 0.044715`` — the same formula
        ``nn.GELU`` used to compose from seven Tensor ops. One node
        instead of seven: one forward list comp (or one C call),
        one backward. Forward saves the tanh values ``t`` (always an
        ``array('f')``, in both paths, so a bench toggling
        ``_C_AVAILABLE`` between forward and backward still works);
        backward is the analytic derivative from the saved ``t`` and
        the live input — the C ``gelu_grads`` kernel when built, the
        Python loop otherwise (the same formula as the tape's
        OP_GELU branch). The grad array is fresh, so ``_accum`` may
        take ownership of it (Day 14 rule, Day 21 ``_from_raw``).
        """
        if _C_AVAILABLE:
            out_flat, t = _gelu_fwd_c(self._data, self.numel)
        else:
            t = array("f", bytes(4 * self.numel))
            out_flat = array("f", bytes(4 * self.numel))
            for i, xv in enumerate(self._data):
                x = float(xv)
                tv = math.tanh(_GELU_C * (x + _GELU_A * x * x * x))
                t[i] = tv
                out_flat[i] = 0.5 * x * (1.0 + tv)
        out = self._new(out_flat, self.shape, (self,), "gelu",
                        lambda: None)

        def _bw():
            if out.grad is not None and self.requires_grad:
                if _C_AVAILABLE:
                    grad = Tensor._from_raw(
                        _gelu_grads_c(out.grad._data, self._data, t,
                                      self.numel),
                        self.shape)
                else:
                    grad = Tensor._from_raw(
                        array("f", [float(gv) * (0.5 * (1.0 + tv)
                                                 + 0.5 * float(xv)
                                                 * (1.0 - tv * tv)
                                                 * _GELU_C
                                                 * (1.0 + 3.0 * _GELU_A
                                                    * float(xv)
                                                    * float(xv)))
                                    for gv, xv, tv in
                                    zip(out.grad._data, self._data, t)]),
                        self.shape)
                self._accum(grad)
        out._backward = _bw
        return out

    def tanh(self) -> "Tensor":
        # Day 30: one C call for the forward when built (op 3) —
        # the Python list comp stays as the fallback. The backward
        # recomputes from the saved input (``self._data``), not
        # from the stored output: the old closure closed over the
        # forward's float64 list, and reading the float32 output
        # instead moves the grad by 1 ulp — the same 1-ulp move
        # that shifted train_tiny_lm's trajectory for exp (see
        # ``unary_grads``). A bench toggling ``_C_AVAILABLE``
        # between forward and backward still works (the gelu
        # pattern, Day 23). The backward grad is built with
        # ``_from_raw`` now (the old ``Tensor(g, ...)`` list
        # construction); the values are the same.
        if _C_AVAILABLE:
            out_flat = _unary_fwd_c(self._data, self.numel, 3)
        else:
            out_flat = array("f", [math.tanh(float(x)) for x in self._data])
        out = self._new(out_flat, self.shape, (self,), "tanh", lambda: None)

        def _bw():
            if out.grad is not None and self.requires_grad:
                if _C_AVAILABLE:
                    grad = Tensor._from_raw(
                        _unary_grads_c(out.grad._data, self._data,
                                       self.numel, 3),
                        self.shape)
                else:
                    # The explicit loop keeps the old formula
                    # exactly (``tv * tv`` — ``tv ** 2`` can
                    # differ by 1 ulp through pow()).
                    g = []
                    for gv, xv in zip(out.grad._data, self._data):
                        tv = math.tanh(float(xv))
                        g.append(float(gv) * (1.0 - tv * tv))
                    grad = Tensor._from_raw(array("f", g), self.shape)
                self._accum(grad)
        out._backward = _bw
        return out

    def exp(self) -> "Tensor":
        # Day 30: one C call for the forward when built (op 0) —
        # the Python list comp stays as the fallback (Day 29
        # already routed the array straight to _new). The kernel
        # raises OverflowError only where ``math.exp`` itself does
        # (x > ~709); a finite result above float32 range
        # saturates to inf on both paths (``array('f')`` does not
        # raise — first assumed otherwise, corrected by test).
        # The backward recomputes from the saved input (see tanh):
        # reading the stored float32 output moved train_tiny_lm's
        # trajectory (12 epochs / 0.4000 -> 11 / 0.5588) by 1 ulp
        # per grad.
        if _C_AVAILABLE:
            out_flat = _unary_fwd_c(self._data, self.numel, 0)
        else:
            out_flat = array("f", [math.exp(float(x)) for x in self._data])
        out = self._new(out_flat, self.shape, (self,),
                        "exp", lambda: None)

        def _bw():
            if out.grad is not None and self.requires_grad:
                if _C_AVAILABLE:
                    grad = Tensor._from_raw(
                        _unary_grads_c(out.grad._data, self._data,
                                       self.numel, 0),
                        self.shape)
                else:
                    grad = Tensor._from_raw(
                        array("f", [float(gv) * math.exp(float(xv))
                                    for gv, xv in zip(out.grad._data, self._data)]),
                        self.shape)
                self._accum(grad)
        out._backward = _bw
        return out

    def log(self) -> "Tensor":
        # Day 30: one C call for the forward when built (op 1) —
        # the Python list comp stays as the fallback (Day 29
        # already routed the array straight to _new). The kernel
        # raises the same ValueError ``math.log`` raises for
        # x <= 0. The backward reads the saved input from
        # ``self._data`` (already float32, so the C and Python
        # grads agree bit-for-bit).
        if _C_AVAILABLE:
            out_flat = _unary_fwd_c(self._data, self.numel, 1)
        else:
            out_flat = array("f", [math.log(float(x)) for x in self._data])
        out = self._new(out_flat, self.shape, (self,),
                        "log", lambda: None)

        def _bw():
            if out.grad is not None and self.requires_grad:
                if _C_AVAILABLE:
                    grad = Tensor._from_raw(
                        _unary_grads_c(out.grad._data, self._data,
                                       self.numel, 1),
                        self.shape)
                else:
                    grad = Tensor._from_raw(
                        array("f", [float(gv) / float(xv)
                                    for gv, xv in zip(out.grad._data, self._data)]),
                        self.shape)
                self._accum(grad)
        out._backward = _bw
        return out

    def sigmoid(self) -> "Tensor":
        # Numerically stable: 1/(1+exp(-x)) for x>=0, exp(x)/(1+exp(x)) for x<0.
        out_flat = []
        for x in self._data:
            x = float(x)
            if x >= 0.0:
                out_flat.append(1.0 / (1.0 + math.exp(-x)))
            else:
                ex = math.exp(x)
                out_flat.append(ex / (1.0 + ex))
        # Day 30: the array is built once in C and _new takes
        # ownership of it (Day 29 exp treatment) instead of
        # routing the list through __init__. The backward still
        # closes over the float64 list — the Day 30 exp lesson:
        # reading the stored float32 output would move the grad
        # by 1 ulp.
        out = self._new(array("f", out_flat), self.shape, (self,),
                        "sigmoid", lambda: None)

        def _bw():
            if out.grad is not None and self.requires_grad:
                g = [float(gv) * ov * (1.0 - ov)
                     for gv, ov in zip(out.grad._data, out_flat)]
                self._accum(Tensor(g, shape=self.shape))
        out._backward = _bw
        return out

    def pow(self, exponent: Number) -> "Tensor":
        """Elementwise power with a scalar exponent: ``x ** p``."""
        p = float(exponent)
        out_flat = [float(x) ** p for x in self._data]
        # Day 30: array straight to _new (same treatment as
        # sigmoid above; the backward reads self._data, not the
        # forward list, so no float64 closure is affected).
        out = self._new(array("f", out_flat), self.shape, (self,),
                        "pow", lambda: None)

        def _bw():
            if out.grad is not None and self.requires_grad:
                g = [float(gv) * p * (float(xv) ** (p - 1.0))
                     for gv, xv in zip(out.grad._data, self._data)]
                self._accum(Tensor(g, shape=self.shape))
        out._backward = _bw
        return out

    def __pow__(self, exponent: Number) -> "Tensor":
        return self.pow(exponent)

    def max(self) -> "Tensor":
        """Scalar Tensor holding the largest element.

        Gradient flows to the first argmax position (ties: first wins).
        """
        idx = max(range(self.numel), key=lambda i: float(self._data[i]))
        # Day 30: array straight to _new (same treatment as pow).
        out = self._new(array("f", [float(self._data[idx])]), (),
                        (self,), "max", lambda: None)

        def _bw():
            if out.grad is not None and self.requires_grad:
                g = [0.0] * self.numel
                g[idx] = float(out.grad._data[0])
                self._accum(Tensor(g, shape=self.shape))
        out._backward = _bw
        return out

    def clamp(self, min_val: Number, max_val: Number) -> "Tensor":
        """Elementwise clamp to ``[min_val, max_val]``.

        Gradient passes through only where the input was inside the
        range (0 where it was clamped).
        """
        lo, hi = float(min_val), float(max_val)
        out_flat = [min(hi, max(lo, float(x))) for x in self._data]
        # Day 30: array straight to _new (same treatment as pow;
        # the backward reads self._data).
        out = self._new(array("f", out_flat), self.shape, (self,),
                        "clamp", lambda: None)

        def _bw():
            if out.grad is not None and self.requires_grad:
                g = [float(gv) if lo <= float(xv) <= hi else 0.0
                     for gv, xv in zip(out.grad._data, self._data)]
                self._accum(Tensor(g, shape=self.shape))
        out._backward = _bw
        return out

    def argmax(self, dim: int | None = None):
        """Index of the largest element (first wins on ties).

        ``dim=None`` returns a flat int. For a 2-d tensor, ``dim=-1`` (or 1)
        returns one index per row, ``dim=0`` one per column.
        No gradient — an index is not differentiable.
        """
        if dim is None:
            return max(range(self.numel), key=lambda i: float(self._data[i]))
        if len(self.shape) != 2:
            raise ValueError("argmax(dim=...) needs a 2-d tensor")
        rows, cols = self.shape
        d = dim % 2
        if d == 1:
            return [max(range(cols), key=lambda c: float(self._data[r * cols + c]))
                    for r in range(rows)]
        return [max(range(rows), key=lambda r: float(self._data[r * cols + c]))
                for c in range(cols)]

    def softmax(self, dim: int = -1) -> "Tensor":
        """Softmax along ``dim`` (default: last). Numerically stable
        (max-subtraction per slice). Gradient is the softmax Jacobian
        applied to the upstream grad, per slice:
        ``grad_i = s_i * (g_i - sum_j g_j * s_j)``.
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
            raise ValueError("softmax only supports 1-d / 2-d tensors")
        if _C_AVAILABLE:
            # Day 26: one C call for the whole forward — the
            # max/exp/sum Python loops are the forward phase's
            # next cost (0.078s own over 1,608 calls per tiny-LM
            # epoch). The kernel returns the same float32 values
            # the list comp below builds, so the backward (which
            # reads the live output) works unchanged on either
            # path, and a bench toggling _C_AVAILABLE between
            # forward and backward still works.
            n_rows = 1 if len(self.shape) == 1 else self.shape[0]
            n_cols = self.numel if len(self.shape) == 1 \
                else self.shape[1]
            d = 1 if len(self.shape) == 1 else dim % 2
            out_flat = _softmax_fwd_c(self._data, n_rows, n_cols, d)
        else:
            out_flat = [0.0] * self.numel
            for sl in slices:
                m = max(float(self._data[i]) for i in sl)
                exps = [math.exp(float(self._data[i]) - m) for i in sl]
                # Day 26: a plain loop, NOT sum(). CPython 3.12's
                # sum() is Neumaier-compensated and differs from a
                # naive sequential add by 1 ulp on some inputs,
                # and the C kernel accumulates naively — the Python
                # path must match it bit-for-bit (the same reason
                # softmax._bw and layer_norm._bw switched on
                # Day 25/26; the forward kept sum() only because
                # it had no C kernel then).
                total = 0.0
                for e in exps:
                    total += e
                for i, e in zip(sl, exps):
                    out_flat[i] = e / total
        out = self._new(out_flat, self.shape, (self,), "softmax", lambda: None)

        def _bw():
            if out.grad is None or not self.requires_grad:
                return
            if _C_AVAILABLE:
                # Day 25: one C call for the whole Jacobian — the
                # per-slice Python loops are the #2 backward sink
                # (0.200s cumulative over 1,608 calls per tiny-LM
                # epoch). The kernel reads the live output values
                # (the same s the Python path reads) and the
                # upstream grad; its array is fresh, so _accum may
                # take ownership of it (Day 14 rule).
                n_rows = 1 if len(self.shape) == 1 else self.shape[0]
                n_cols = self.numel if len(self.shape) == 1 \
                    else self.shape[1]
                d = 1 if len(self.shape) == 1 else dim % 2
                g_arr = _softmax_grads_c(out.grad._data, out._data,
                                         n_rows, n_cols, d)
                self._accum(Tensor._from_raw(g_arr, self.shape))
                return
            g_flat = [0.0] * self.numel
            for sl in slices:
                s = [float(out._data[i]) for i in sl]
                g = [float(out.grad._data[i]) for i in sl]
                # Day 25 (fix): a plain loop, NOT sum(). CPython
                # 3.12's sum() uses Neumaier compensated summation,
                # which differs from a naive sequential add by 1 ulp
                # on some inputs — and the catastrophic cancellation
                # in s*(g-dot) below (g and dot agree to ~11 digits
                # on a peaked softmax row) amplifies that 1 ulp into
                # a ~6e-6 relative difference in the grad. The C
                # kernel accumulates naively, so the Python path must
                # too, to stay bit-identical to it on every Python
                # version (3.11's sum() was naive, 3.12's is not).
                dot = 0.0
                for gi, si in zip(g, s):
                    dot += gi * si
                for i, gi, si in zip(sl, g, s):
                    g_flat[i] = si * (gi - dot)
            # Day 24: the grad array is built directly and wrapped
            # with _from_raw — the Jacobian loops stay, but the
            # Tensor.__init__ call goes (this was 1,608
            # constructions/epoch, the top remaining backward
            # construction site). The array is fresh, so _accum may
            # take ownership of it (Day 14 rule).
            self._accum(Tensor._from_raw(array("f", g_flat), self.shape))
        out._backward = _bw
        return out

    def layer_norm(self, eps: float = 1e-5) -> "Tensor":
        """LayerNorm over the last dim (per row for 2-d, whole tensor
        for 1-d): ``(x - mean) / sqrt(var + eps)`` per row.

        No learnable parameters here — the ``nn.LayerNorm`` module adds
        gamma / beta on top. Gradient is the standard formula, using
        the saved normalised values and per-row inverse std:
        ``dx = inv * (dy - mean(dy) - x_hat * mean(dy * x_hat))``.
        """
        if len(self.shape) == 1:
            slices = [(0, self.numel)]
        elif len(self.shape) == 2:
            rows, cols = self.shape
            slices = [(r * cols, (r + 1) * cols) for r in range(rows)]
        else:
            raise ValueError("layer_norm only supports 1-d / 2-d tensors")
        if _C_AVAILABLE:
            # Day 25: one C call for the whole forward — the
            # mean/var loops are the forward phase's top sink
            # (0.400s own over 1,608 calls per tiny-LM epoch).
            # The kernel returns out, the saved x_hat and the
            # per-row inv_std; x_hat and inv_std stay as
            # array('f') (the backward slices and indexes them
            # the same way it did the lists — see the float32
            # note below, which is why they are arrays in both
            # paths). Backward is unchanged and calls no C, so
            # a bench toggling _C_AVAILABLE between forward and
            # backward still works.
            n_rows = 1 if len(self.shape) == 1 else self.shape[0]
            n_cols = self.numel if len(self.shape) == 1 else self.shape[1]
            out_arr, x_hat, inv_arr = _layer_norm_fwd_c(
                self._data, n_rows, n_cols, eps)
            inv_std = inv_arr
            out = self._new(out_arr, self.shape, (self,), "layer_norm",
                            lambda: None)
        else:
            out_flat = [0.0] * self.numel
            x_hat = [0.0] * self.numel
            inv_std: list[float] = []
            for s, e in slices:
                n = e - s
                # Day 25 (fix): plain loops, NOT sum(). CPython
                # 3.12's sum() is Neumaier-compensated and differs
                # from a naive sequential add by 1 ulp on some
                # inputs (e.g. [1.0, 1e-16, ...] — compensated
                # keeps the small terms, naive drops them), and the
                # C kernel accumulates naively; the Python path must
                # match it bit-for-bit so the two paths train the
                # same trajectory on every Python version.
                mean = 0.0
                for i in range(s, e):
                    mean += float(self._data[i])
                mean /= n
                var = 0.0
                for i in range(s, e):
                    d = float(self._data[i]) - mean
                    var += d * d
                var /= n
                inv = 1.0 / math.sqrt(var + eps)
                inv_std.append(inv)
                for i in range(s, e):
                    x_hat[i] = (float(self._data[i]) - mean) * inv
                    out_flat[i] = x_hat[i]
            out = self._new(out_flat, self.shape, (self,), "layer_norm",
                            lambda: None)
        # Day 25 (fix): the saved values are float32 in BOTH paths.
        # The C kernel stores x_hat / inv_std as float32; the Python
        # path above keeps them as doubles — and that ~1e-7 difference
        # flips the tiny-LM trajectory (the Day 25 probe: C-on stops
        # at epoch 11, train 0.4188, ppl 1.00; C-off explodes at
        # epoch 15, train 7.4056, and fails the example's assert —
        # the same Adam + early-stopping amplification Day 20
        # documented). Rounding the saved values to float32 in both
        # paths makes the op bit-identical across the toggle, so a
        # no-compiler machine trains the same trajectory as a C
        # machine. The forward output was already bit-identical.
        if not isinstance(x_hat, array):
            x_hat = array("f", x_hat)
        if not isinstance(inv_std, array):
            inv_std = array("f", inv_std)

        def _bw():
            if out.grad is None or not self.requires_grad:
                return
            if _C_AVAILABLE:
                # Day 26: one C call for the whole grad — the two
                # per-row mean loops are the top backward sink
                # (0.165s cumulative over 1,608 calls per tiny-LM
                # epoch). The kernel reads the saved x_hat /
                # inv_std (float32 in both paths since Day 25) and
                # the upstream grad; its array is fresh, so _accum
                # may take ownership of it (Day 14 rule).
                n_rows = 1 if len(self.shape) == 1 else self.shape[0]
                n_cols = self.numel if len(self.shape) == 1 \
                    else self.shape[1]
                g_arr = _layer_norm_grads_c(out.grad._data, x_hat,
                                            inv_std, n_rows, n_cols)
                self._accum(Tensor._from_raw(g_arr, self.shape))
                return
            g_flat = [0.0] * self.numel
            for k, (s, e) in enumerate(slices):
                n = e - s
                inv = inv_std[k]
                dy = [float(out.grad._data[i]) for i in range(s, e)]
                xh = x_hat[s:e]
                # Day 26: plain loops, NOT sum(). CPython 3.12's
                # sum() is Neumaier-compensated and differs from a
                # naive sequential add by 1 ulp on some inputs,
                # and the C kernel accumulates naively — the Python
                # path must match it bit-for-bit (the same reason
                # softmax._bw switched on Day 25; this backward
                # kept sum() only because it had no C kernel then).
                mean_dy = 0.0
                for d in dy:
                    mean_dy += d
                mean_dy /= n
                mean_dy_xh = 0.0
                for d, xx in zip(dy, xh):
                    mean_dy_xh += d * xx
                mean_dy_xh /= n
                for j, i in enumerate(range(s, e)):
                    g_flat[i] = inv * (dy[j] - mean_dy - xh[j] * mean_dy_xh)
            self._accum(Tensor._from_raw(array("f", g_flat), self.shape))
        out._backward = _bw
        return out

    def sum(self) -> "Tensor":
        total = sum(float(x) for x in self._data)
        # Day 29: the 1-element list went through __init__ (804
        # constructions/epoch) — a fresh 1-element array goes
        # straight to _new_raw via _new (Day 28 ownership).
        out = self._new(array("f", [total]), (), (self,), "sum", lambda: None)

        def _bw():
            if out.grad is not None and self.requires_grad:
                gv = float(out.grad._data[0])
                self._accum(Tensor._from_raw(
                    array("f", [gv] * self.numel), self.shape))
        out._backward = _bw
        return out

    def mean(self) -> "Tensor":
        return self.sum() / float(self.numel)

    def reshape(self, *shape) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        else:
            shape = tuple(shape)
        if _numel(shape) != self.numel:
            raise ValueError(f"reshape {self.shape} to {shape}: size mismatch")
        # Day 29: the slice is already a fresh array('f') copy (C),
        # so _new takes ownership of it instead of list() + __init__
        # (this was 402 constructions/epoch). Never pass self._data
        # itself — _new_raw takes ownership, and self still owns it.
        out = self._new(self._data[:], shape, (self,), "reshape", lambda: None)
        orig = self.shape

        def _bw():
            if out.grad is not None and self.requires_grad:
                self._accum(Tensor._from_raw(
                    array("f", out.grad._data), orig))
        out._backward = _bw
        return out

    # -- backward ---------------------------------------------------------------
    def backward(self, grad: "Tensor | None" = None) -> None:
        if self.numel != 1 and grad is None:
            raise ValueError("backward() needs a scalar tensor or explicit grad")
        if grad is None:
            grad = Tensor([1.0], shape=())
        if self.grad is None:
            self.grad = grad.detach()
            self._grad_shared = False  # the root grad is a fresh copy
        # topological order (post-order DFS)
        topo: list[Tensor] = []
        visited: set[Tensor] = set()
        expanded: set[Tensor] = set()

        # Day 28: iterative post-order DFS — the recursive build was
        # backward's top sink (0.073s own / 0.103s cumulative over
        # 63,516 calls per tiny-LM epoch, ~1.15 us/call of
        # function-call overhead per node). Parents are pushed
        # reversed, so they pop in order and the topo order — and
        # therefore the grad-accumulation order — is identical to
        # the recursive version (pinned by the deep-chain test and
        # by train_tiny_lm's bit-identical trajectory). A side
        # benefit: no recursion limit on deep graphs (a 2,000-node
        # chain used to RecursionError).
        #
        # Day 32: the (node, done) marker tuples are gone. The
        # stack holds bare nodes; a node is pushed a second time
        # as its own post-order marker, and membership in
        # ``expanded`` tells the marker pop from a first pop.
        # That is unambiguous: a duplicate push of an expanded
        # node could only be popped before its marker if the
        # pushing node were both a descendant of it (popped inside
        # its subtree) and its child — a cycle, which the graph
        # cannot contain. The marker pop discards the node from
        # ``expanded``, so a later duplicate pop falls through to
        # the ``visited`` check. Sets hold the Tensors themselves
        # (Tensor defines no __eq__/__hash__, so hashing is by
        # identity — the same key id() gave, without the call).
        # 1–2 parents (every op except cat) are pushed directly
        # instead of building a reversed() iterator. Measured on
        # a 243-node graph: walk 124 -> 96 us, topo order
        # identical (also on 200 random DAGs in the Day 32 tests).
        stack: list[Tensor] = [self]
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
                # Day 29: a node that does not require grad has no
                # ancestor that does — requires_grad propagates
                # forward at construction (a node requires grad iff
                # some parent does) — and every _bw closure guards
                # its accumulation on the parent's requires_grad
                # (audited: all 32 closures in this file), so this
                # whole subtree's backward is a no-op and none of
                # its grads is ever read (the Day 29 probe finds 0
                # non-requiring nodes with a grad set). Skip it:
                # in the tiny-LM epoch this drops the constant
                # leaves (SDPA mask, one-hot masks, positions —
                # 56 nodes per batch) from topo. The check is on
                # the node's own property, not the path, so a
                # requiring node is never skipped — and a skipped
                # node cannot hide a requiring ancestor, because
                # such an ancestor would make the node require grad.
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
        for node in reversed(topo):
            # Day 32: grad leaves built by _from_raw carry the
            # shared _noop_backward — skip that call instead of
            # paying for it per leaf. Identity, not _prev: a
            # replaced _backward (the Day 28 topo-order probe)
            # must still run.
            bw = node._backward
            if bw is not _noop_backward:
                bw()

    # -- dunder helpers ---------------------------------------------------------
    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, data={self.tolist()}, requires_grad={self.requires_grad})"

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("scalar Tensor has no len()")
        return self.shape[0]

    def __getitem__(self, idx):
        # Row indexing for 2-d, element indexing for 1-d. Returns a Tensor.
        # Preserves the autograd graph: grad flows back to the sliced row.
        # Day 31: same machinery treatment as narrow — the backward
        # closure is defined before ``out`` and passed straight to
        # ``_new`` (no placeholder lambda), shape/numel are captured
        # locals, and the zeroed grad array is ``array("f", [0.0]) *
        # numel``. This ``_bw2`` (804 calls/epoch, the CrossEntropy
        # row gather) is the closure Day 30's profile note meant;
        # narrow's own ``_bw2`` runs 6,432 calls/epoch.
        if len(self.shape) == 1:
            shape = self.shape
            n = shape[0]
            i = idx if idx >= 0 else idx + n

            def _bw1():
                if out.grad is not None and self.requires_grad:
                    # Day 23: grad array built directly + _from_raw
                    # (no Tensor.__init__); fresh, so _accum may
                    # take ownership (Day 14 rule).
                    g = array("f", [0.0]) * n
                    g[i] = float(out.grad._data[0])
                    self._accum(Tensor._from_raw(g, shape))

            # Day 29: a fresh 1-element array goes straight to
            # _new_raw via _new (Day 28 ownership).
            out = self._new(array("f", [float(self._data[i])]), (),
                            (self,), "getitem", _bw1)
            return out
        if len(self.shape) == 2:
            shape = self.shape
            rows, cols = shape
            numel = rows * cols
            r = idx if idx >= 0 else idx + rows
            start = r * cols

            def _bw2():
                if out.grad is not None and self.requires_grad:
                    g = array("f", [0.0]) * numel
                    if _C_AVAILABLE:
                        # Day 32: a row scatter is exactly
                        # narrow(dim=0, start=r, length=1)'s
                        # backward, so reuse its in-place C
                        # scatter instead of the Python loop over
                        # cols (384 wide at the CrossEntropy site:
                        # 0.058s own over 804 calls/epoch, backward's
                        # biggest per-call closure on Day 31). The
                        # array is fresh, so _accum may take
                        # ownership of it (Day 14 rule). Values are
                        # copied float32 -> float32, bit-identical
                        # to the loop below, which stays the
                        # fallback. The 1-d _bw1 keeps its single
                        # Python assignment — one element does not
                        # pay for a C call.
                        _narrow_scatter_into_c(
                            g, out.grad._data, rows, cols, 0, r, 1)
                    else:
                        for c in range(cols):
                            g[start + c] = float(out.grad._data[c])
                    self._accum(Tensor._from_raw(g, shape))

            # Day 29: the row slice is already a fresh array('f')
            # copy (C) — _new takes ownership of it.
            out = self._new(self._data[start:start + cols], (cols,),
                            (self,), "getitem", _bw2)
            return out
        raise ValueError("getitem only supports 1-d / 2-d on Day 1")

    def gather_rows(self, indices) -> "Tensor":
        """Gather rows by index: ``out[i] = self[indices[i]]``.

        Only 2-d. ``indices`` is a list of ints in ``[0, rows)``.
        Gradient scatter-adds into the parent rows, so a row used
        twice gets the sum of both grads (what ``nn.Embedding`` needs).
        """
        if len(self.shape) != 2:
            raise ValueError("gather_rows only supports 2-d tensors")
        shape = self.shape
        rows, cols = shape
        numel = rows * cols
        idxs = [int(i) for i in indices]
        for i in idxs:
            if not 0 <= i < rows:
                raise IndexError(f"gather_rows index {i} out of range "
                                 f"for {rows} rows")
        out_flat: list[float] = []
        for i in idxs:
            start = i * cols
            out_flat.extend(float(x) for x in self._data[start:start + cols])

        def _bw():
            if out.grad is not None and self.requires_grad:
                # Day 24: grad scatter built as a zeroed array
                # directly + _from_raw; fresh, so _accum may take
                # ownership (Day 14 rule). Day 31: captured
                # shape/numel locals, mul-zeroed array, and the
                # closure passed straight to _new (no placeholder).
                g = array("f", [0.0]) * numel
                for r, i in enumerate(idxs):
                    for c in range(cols):
                        g[i * cols + c] += float(out.grad._data[r * cols + c])
                self._accum(Tensor._from_raw(g, shape))

        # Day 29: array straight to _new (this was 402
        # constructions/epoch); the list comp stays.
        out = self._new(array("f", out_flat), (len(idxs), cols), (self,),
                        "gather_rows", _bw)
        return out

    def narrow(self, dim: int, start: int, length: int) -> "Tensor":
        """Slice a contiguous block along ``dim``: ``out`` is
        ``self`` with ``length`` entries starting at ``start``.

        1-d: ``dim`` must be 0. 2-d: ``dim`` 0 slices rows, 1 slices
        columns. Gradient scatters back into the parent (zeros
        outside the block) — what splits a Q/K/V projection into
        attention heads, and a weight matrix into per-head blocks.

        Day 31: the backward closure is defined before ``out``
        exists (it reads ``out`` at backward time) and passed
        straight to ``_new``/``_new_raw`` — no placeholder
        ``lambda: None`` built and then overwritten — and
        shape/numel are captured locals instead of ``self.shape``
        / the ``self.numel`` property (a ``_numel`` loop) on every
        backward call. (Day 30's note called this backward's
        biggest per-call closure at 804 calls — that ``_bw2``
        was actually ``__getitem__``'s; narrow's runs 6,432
        calls/epoch.) Most of the cost is the zeroed grad
        array + C scatter, which
        stay — this only removes the machinery around them. The
        zeroed array is ``array("f", [0.0]) * numel``: measured
        354 vs 427 ns at numel=128 and 377 vs 467 ns at 256
        against ``array("f", bytes(4 * numel))`` (slower at 64,
        which is not an epoch shape).
        """
        if len(self.shape) == 1:
            if dim != 0:
                raise ValueError(f"narrow dim {dim} out of range for 1-d")
            shape = self.shape
            n = shape[0]
            if not 0 <= start and start + length <= n and length >= 0:
                raise IndexError(f"narrow(0, {start}, {length}) out of "
                                 f"range for length {n}")

            def _bw1():
                if out.grad is not None and self.requires_grad:
                    g_arr = array("f", [0.0]) * n
                    if _C_AVAILABLE:
                        # Day 28: the scatter writes into the
                        # caller's zeroed array in place — no
                        # bytes object, no frombytes copy. The
                        # array is fresh, so _accum may take
                        # ownership of it (Day 14 rule).
                        _narrow_scatter_into_c(
                            g_arr, out.grad._data, 1, n, 1,
                            start, length)
                    else:
                        # Day 22: grad array built directly +
                        # _from_raw (no Tensor.__init__).
                        for i in range(length):
                            g_arr[start + i] = float(
                                out.grad._data[i])
                    self._accum(Tensor._from_raw(g_arr, shape))

            if _C_AVAILABLE:
                # Day 27: C slice + _new_raw (no list comp, no
                # __init__ copy) — narrow was forward's top sink.
                out = self._new_raw(
                    _narrow_fwd_c(self._data, 1, n, 1, start, length),
                    (length,), (self,), "narrow", _bw1)
            else:
                out_flat = [float(x) for x in
                            self._data[start:start + length]]
                out = self._new(out_flat, (length,), (self,), "narrow",
                                _bw1)
            return out
        if len(self.shape) == 2:
            shape = self.shape
            rows, cols = shape
            numel = rows * cols
            n = rows if dim == 0 else cols if dim == 1 else -1
            if n < 0:
                raise ValueError(f"narrow dim {dim} out of range for 2-d")
            if not 0 <= start and start + length <= n and length >= 0:
                raise IndexError(f"narrow({dim}, {start}, {length}) out "
                                 f"of range for size {n}")
            out_shape = (length, cols) if dim == 0 else (rows, length)

            def _bw2():
                if out.grad is not None and self.requires_grad:
                    g_arr = array("f", [0.0]) * numel
                    if _C_AVAILABLE:
                        # Day 28: same in-place scatter as _bw1.
                        _narrow_scatter_into_c(
                            g_arr, out.grad._data, rows, cols, dim,
                            start, length)
                    elif dim == 0:
                        # Day 22: same _from_raw treatment as
                        # _bw1 (index loops stay, __init__ goes).
                        for r in range(length):
                            for c in range(cols):
                                g_arr[(start + r) * cols + c] = float(
                                    out.grad._data[r * cols + c])
                    else:
                        for r in range(rows):
                            for c in range(length):
                                g_arr[r * cols + start + c] = float(
                                    out.grad._data[r * length + c])
                    self._accum(Tensor._from_raw(g_arr, shape))

            if _C_AVAILABLE:
                # Day 27: same C slice as the 1-d case.
                out = self._new_raw(
                    _narrow_fwd_c(self._data, rows, cols, dim,
                                  start, length),
                    out_shape, (self,), "narrow", _bw2)
            else:
                if dim == 0:
                    out_flat = []
                    for r in range(start, start + length):
                        out_flat.extend(float(x) for x in
                                        self._data[r * cols:(r + 1) * cols])
                else:
                    out_flat = []
                    for r in range(rows):
                        base = r * cols
                        out_flat.extend(
                            float(self._data[base + c])
                            for c in range(start, start + length))
                out = self._new(out_flat, out_shape, (self,), "narrow",
                                _bw2)
            return out
        raise ValueError("narrow only supports 1-d / 2-d tensors")

    @classmethod
    def cat(cls, tensors, dim: int = 0) -> "Tensor":
        """Concatenate tensors along ``dim`` (the inverse of ``narrow``).

        1-d: ``dim`` must be 0 (flat concat). 2-d: ``dim`` 0 stacks
        rows (all inputs need the same column count), ``dim`` 1 joins
        columns (same row count). Gradient slices back into each
        input — what stacks per-row logits into one batch tensor.
        """
        tensors = list(tensors)
        if not tensors:
            raise ValueError("cat needs at least one tensor")
        for t in tensors:
            if not isinstance(t, Tensor):
                raise ValueError(f"cat needs Tensors, got {type(t).__name__}")
        ndim = len(tensors[0].shape)
        if ndim not in (1, 2):
            raise ValueError(f"cat only supports 1-d / 2-d, "
                             f"got shape {tensors[0].shape}")
        for t in tensors[1:]:
            if len(t.shape) != ndim:
                raise ValueError("cat needs all tensors to have the "
                                 f"same ndim, got {tensors[0].shape} "
                                 f"vs {t.shape}")
        if ndim == 1:
            if dim != 0:
                raise ValueError(f"cat dim {dim} out of range for 1-d")
            out_flat = [float(x) for t in tensors for x in t._data]
            out_shape = (sum(t.shape[0] for t in tensors),)
            sizes = [t.shape[0] for t in tensors]
        else:
            if dim not in (0, 1):
                raise ValueError(f"cat dim {dim} out of range for 2-d")
            if dim == 0:
                cols = tensors[0].shape[1]
                for t in tensors[1:]:
                    if t.shape[1] != cols:
                        raise ValueError(
                            "cat dim=0 needs matching column counts, "
                            f"got {tensors[0].shape} vs {t.shape}")
                out_flat = [float(x) for t in tensors for x in t._data]
                out_shape = (sum(t.shape[0] for t in tensors), cols)
                sizes = [t.shape[0] * cols for t in tensors]
            else:
                rows = tensors[0].shape[0]
                for t in tensors[1:]:
                    if t.shape[0] != rows:
                        raise ValueError(
                            "cat dim=1 needs matching row counts, "
                            f"got {tensors[0].shape} vs {t.shape}")
                out_flat = []
                for r in range(rows):
                    for t in tensors:
                        cols = t.shape[1]
                        base = r * cols
                        out_flat.extend(float(x) for x in
                                        t._data[base:base + cols])
                out_shape = (rows, sum(t.shape[1] for t in tensors))
                sizes = None  # dim=1 slices per row, handled below
        # Day 29: array straight to _new (the list comp stays).
        out = tensors[0]._new(array("f", out_flat), out_shape, tuple(tensors),
                              "cat", lambda: None)

        def _bw():
            if out.grad is None:
                return
            if ndim == 1 or dim == 0:
                offset = 0
                for t, n in zip(tensors, sizes):
                    if t.requires_grad:
                        g = [float(x) for x in
                             out.grad._data[offset:offset + n]]
                        # Day 29: same _from_raw treatment as the
                        # exp/log backward (this was 402
                        # constructions/epoch).
                        t._accum(Tensor._from_raw(array("f", g),
                                                  t.shape))
                    offset += n
            else:  # 2-d, dim == 1
                rows, out_cols = out_shape
                offset = 0
                for t in tensors:
                    cols = t.shape[1]
                    if t.requires_grad:
                        g = [0.0] * t.numel
                        for r in range(rows):
                            src = r * out_cols + offset
                            dst = r * cols
                            for c in range(cols):
                                g[dst + c] = float(
                                    out.grad._data[src + c])
                        # Day 29: same _from_raw treatment.
                        t._accum(Tensor._from_raw(array("f", g),
                                                  t.shape))
                    offset += cols
        out._backward = _bw
        return out
