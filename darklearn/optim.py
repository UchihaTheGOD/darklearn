"""darklearn.optim — SGD (with momentum) and Adam (pure stdlib)."""

from __future__ import annotations

import math
from array import array

from .darkcore import C_AVAILABLE as _C_AVAILABLE
from .darkcore import adam_step_c as _adam_step_c
from .darkcore import clip_grads_c as _clip_grads_c
from .darkcore import fused_sgd_step
from .tensor import Tensor


class Optimizer:
    def __init__(self, params, lr: float):
        self.params = list(params)
        self.lr = float(lr)

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self):  # pragma: no cover
        raise NotImplementedError

    def state_dict(self) -> dict:
        """Plain-data snapshot of the optimizer (lr + per-param state),
        keyed by param index so it survives a save/load round-trip."""
        return {"lr": self.lr}

    def load_state_dict(self, state: dict) -> None:
        """Restore a snapshot from ``state_dict()``. The optimizer
        must already hold the same params in the same order."""
        if "lr" in state:
            self.lr = float(state["lr"])


def _indexed_state(vecs: dict, params) -> dict:
    """Per-param lists keyed by param index (``vecs`` is keyed by
    ``id(param)`` internally)."""
    return {i: list(vecs.get(id(p), [0.0] * p.numel))
            for i, p in enumerate(params)}


def _load_indexed(vecs: dict, state: dict, key: str, params,
                  as_array: bool = False) -> None:
    """Restore per-param lists from ``state[key]`` into ``vecs``.

    ``as_array=True`` stores ``array('d')`` instead of a list (the
    Adam moments, Day 27 — same float64 values, C-buffer ready)."""
    saved = state.get(key, {})
    for i, values in saved.items():
        i = int(i)
        if not 0 <= i < len(params):
            raise ValueError(f"optimizer state key {key}[{i}] has no "
                             f"matching param ({len(params)} params)")
        if len(values) != params[i].numel:
            raise ValueError(f"optimizer state {key}[{i}] has "
                             f"{len(values)} values, param has "
                             f"{params[i].numel}")
        vals = [float(x) for x in values]
        vecs[id(params[i])] = array("d", vals) if as_array else vals


class SGD(Optimizer):
    """Stochastic gradient descent, optionally with momentum and weight decay.

    ``fused=True`` steps through ``darklearn.darkcore.fused_sgd_step``
    instead of the per-element Python loop: one in-place pass over
    each param's raw ``array('f')`` (the C core when built, else the
    pure-Python fused loop — same maths, same result to float32
    rounding). The momentum state stays in ``self._vel`` as plain
    lists, so ``state_dict`` / ``load_state_dict`` work unchanged;
    the fused step just converts the lists to ``array('f')`` for the
    call and back afterwards (C-level copies, no Python loop).
    """

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.0,
                 weight_decay: float = 0.0, fused: bool = False):
        super().__init__(params, lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.fused = bool(fused)
        self._vel: dict[int, list[float]] = {}

    def state_dict(self) -> dict:
        state = super().state_dict()
        state["vel"] = _indexed_state(self._vel, self.params)
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        _load_indexed(self._vel, state, "vel", self.params)

    def step(self) -> None:
        if self.fused:
            self._step_fused()
            return
        for p in self.params:
            if p.grad is None:
                continue
            g = [float(x) for x in p.grad._data]
            if self.weight_decay:
                g = [gi + self.weight_decay * float(pi)
                     for gi, pi in zip(g, p._data)]
            if self.momentum:
                v = self._vel.get(id(p))
                if v is None:
                    v = [0.0] * len(g)
                    self._vel[id(p)] = v
                v[:] = [self.momentum * vi + gi for vi, gi in zip(v, g)]
                update = v
            else:
                update = g
            for i in range(p.numel):
                p._data[i] -= self.lr * update[i]

    def _step_fused(self) -> None:
        """One fused step over the params' raw arrays (see class docstring)."""
        params, grads, state, stepped = [], [], [], []
        for p in self.params:
            if p.grad is None:
                continue
            stepped.append(p)
            params.append(p._data)
            grads.append(p.grad._data)
            v = self._vel.get(id(p)) if self.momentum else None
            state.append(array("f", v) if v is not None else None)
        if not params:
            return
        state = fused_sgd_step(params, grads, self.lr, self.momentum,
                               self.weight_decay, state)
        for p, v in zip(stepped, state):
            if v is not None:
                self._vel[id(p)] = list(v)


class Adam(Optimizer):
    """Adam optimiser (Kingma & Ba, 2014)."""

    def __init__(self, params, lr: float = 0.001, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(params, lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.t = 0
        self._m: dict[int, array] = {}
        self._v: dict[int, array] = {}

    def state_dict(self) -> dict:
        state = super().state_dict()
        state["t"] = self.t
        state["m"] = _indexed_state(self._m, self.params)
        state["v"] = _indexed_state(self._v, self.params)
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        if "t" in state:
            self.t = int(state["t"])
        _load_indexed(self._m, state, "m", self.params, as_array=True)
        _load_indexed(self._v, state, "v", self.params, as_array=True)

    def step(self) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        for p in self.params:
            if p.grad is None:
                continue
            m = self._m.setdefault(id(p), array("d", bytes(8 * p.numel)))
            v = self._v.setdefault(id(p), array("d", bytes(8 * p.numel)))
            if _C_AVAILABLE:
                # Day 27: one C call per param — clip+step is now
                # bigger than backward and this loop was ~70% of it.
                # m/v are array('d'), the same float64 values the
                # list state held, so the step is bit-identical to
                # the Python loop below (pinned in test_day27.py).
                _adam_step_c(p._data, p.grad._data, m, v, self.lr,
                             b1, b2, bc1, bc2, self.eps,
                             self.weight_decay, False)
                continue
            for i in range(p.numel):
                gi = float(p.grad._data[i])
                if self.weight_decay:
                    gi += self.weight_decay * float(p._data[i])
                m[i] = b1 * m[i] + (1.0 - b1) * gi
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi
                m_hat = m[i] / bc1
                v_hat = v[i] / bc2
                p._data[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)


class AdamW(Optimizer):
    """Adam with decoupled weight decay (Loshchilov & Hutter, 2017).

    Unlike ``Adam(weight_decay=...)``, which adds ``wd * p`` to the
    gradient (so the decay is rescaled by Adam's adaptive step), AdamW
    decays the weights directly: ``p -= lr * wd * p`` before the Adam
    update. Same betas/eps/bias-correction as Adam.
    """

    def __init__(self, params, lr: float = 0.001, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.01):
        super().__init__(params, lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.t = 0
        self._m: dict[int, array] = {}
        self._v: dict[int, array] = {}

    def state_dict(self) -> dict:
        state = super().state_dict()
        state["t"] = self.t
        state["m"] = _indexed_state(self._m, self.params)
        state["v"] = _indexed_state(self._v, self.params)
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        if "t" in state:
            self.t = int(state["t"])
        _load_indexed(self._m, state, "m", self.params, as_array=True)
        _load_indexed(self._v, state, "v", self.params, as_array=True)

    def step(self) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        for p in self.params:
            if p.grad is None:
                continue
            m = self._m.setdefault(id(p), array("d", bytes(8 * p.numel)))
            v = self._v.setdefault(id(p), array("d", bytes(8 * p.numel)))
            if _C_AVAILABLE:
                # Day 27: same C step as Adam, decoupled=True — the
                # kernel stores the decay float32 first, exactly
                # like the Python decay loop below.
                _adam_step_c(p._data, p.grad._data, m, v, self.lr,
                             b1, b2, bc1, bc2, self.eps,
                             self.weight_decay, True)
                continue
            # decoupled decay first: plain SGD-style shrink, NOT in the grad
            if self.weight_decay:
                for i in range(p.numel):
                    p._data[i] -= self.lr * self.weight_decay * float(p._data[i])
            for i in range(p.numel):
                gi = float(p.grad._data[i])
                m[i] = b1 * m[i] + (1.0 - b1) * gi
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi
                m_hat = m[i] / bc1
                v_hat = v[i] / bc2
                p._data[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)


__all__ = ["Optimizer", "SGD", "Adam", "AdamW", "StepLR", "CosineAnnealingLR",
           "clip_grad_norm_"]


# -- learning-rate schedulers -------------------------------------------------

class StepLR:
    """Multiply the optimizer lr by ``gamma`` every ``step_size`` steps."""

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1):
        self.optimizer = optimizer
        self.step_size = int(step_size)
        self.gamma = float(gamma)
        self._count = 0

    def step(self) -> None:
        self._count += 1
        if self._count % self.step_size == 0:
            self.optimizer.lr *= self.gamma

    def get_lr(self) -> float:
        return self.optimizer.lr


class CosineAnnealingLR:
    """Cosine-decay the lr from its starting value to ``eta_min`` over ``T_max`` steps."""

    def __init__(self, optimizer: Optimizer, T_max: int, eta_min: float = 0.0):
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.T_max = int(T_max)
        self.eta_min = float(eta_min)
        self._t = 0

    def step(self) -> None:
        self._t += 1
        t = min(self._t, self.T_max)
        cos = math.cos(math.pi * t / self.T_max)
        self.optimizer.lr = self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1.0 + cos)

    def get_lr(self) -> float:
        return self.optimizer.lr


# -- gradient clipping ---------------------------------------------------------

def clip_grad_norm_(params, max_norm: float) -> float:
    """Scale all grads so their total L2 norm is at most ``max_norm``.

    Returns the total norm before clipping. No-op when no grads exist
    or the norm is already within budget.
    """
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    if _C_AVAILABLE:
        # Day 27: one C call for norm + scale over all grads (the
        # norm sum is Neumaier-compensated like sum() below, so the
        # returned norm and the scaled grads are bit-identical).
        return _clip_grads_c([g._data for g in grads], max_norm)
    total = math.sqrt(sum(float(x) * float(x)
                          for g in grads for x in g._data))
    if total <= max_norm or total == 0.0:
        return total
    scale = max_norm / total
    for g in grads:
        for i in range(g.numel):
            g._data[i] *= scale
    return total
