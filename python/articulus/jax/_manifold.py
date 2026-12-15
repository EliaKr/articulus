"""Differentiable SE(3), SO(3), SE(2), and Configuration JAX PyTrees."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import _primitives
from ._ffi import ModelLayout, ModelRef, _require_jax, dtype_suffix, get_model_ref

_PYTREES_REGISTERED = False

# group_id -> (V, D, P, Z)
_GROUP_DIMS = {
    0: (7, 6, 3, 9),  # se3
    1: (4, 3, 3, 6),  # so3
    2: (3, 3, 2, 4),  # se2
}


def _flatten_batch(arr, last_dim: int, name: str):
    if arr.ndim == 0 or arr.shape[-1] != last_dim:
        raise ValueError(f"{name} must have last dimension {last_dim}; got shape {arr.shape}")
    batch_shape = arr.shape[:-1]
    batch_size = 1
    for d in batch_shape:
        batch_size *= d
    return arr.reshape(batch_size, last_dim), batch_shape


def _check_same_batch(a, b, names: str):
    if a.shape[:-1] != b.shape[:-1]:
        raise ValueError(
            f"{names} must have the same batch shape; got {a.shape[:-1]} and {b.shape[:-1]}"
        )
    if a.dtype != b.dtype:
        raise ValueError(f"{names} must have the same dtype; got {a.dtype} and {b.dtype}")


def _decode(group: int, op: int, z):
    jax = _require_jax()
    import jax.numpy as jnp

    _ensure_pytrees()
    _primitives._ensure_primitives()
    V, D, _, Z = _GROUP_DIMS[group]
    in_dim = D if op == 0 else Z
    z_arr = jnp.asarray(z)
    dtype_suffix(z_arr.dtype)
    z_2d, batch_shape = _flatten_batch(z_arr, in_dim, "xi" if op == 0 else "z")
    val_2d = _primitives.manifold_unary_p.bind(jax.lax.stop_gradient(z_2d), group=group, op=op)
    car_2d = _primitives.manifold_decode_car_p.bind(z_2d, group=group, op=op)
    return val_2d.reshape(*batch_shape, V), car_2d.reshape(*batch_shape, D)


def _compose(group: int, a, b):
    jax = _require_jax()
    _ensure_pytrees()
    _primitives._ensure_primitives()
    V, D, _, _ = _GROUP_DIMS[group]
    _check_same_batch(a.value, b.value, "a and b")
    av_2d, batch_shape = _flatten_batch(a.value, V, "a.value")
    ac_2d, _ = _flatten_batch(a.carrier, D, "a.carrier")
    bv_2d, _ = _flatten_batch(b.value, V, "b.value")
    bc_2d, _ = _flatten_batch(b.carrier, D, "b.carrier")
    val_2d = _primitives.manifold_binary_p.bind(
        jax.lax.stop_gradient(av_2d), jax.lax.stop_gradient(bv_2d), group=group, op=0
    )
    car_2d = _primitives.manifold_compose_car_p.bind(bv_2d, ac_2d, bc_2d, group=group)
    return val_2d.reshape(*batch_shape, V), car_2d.reshape(*batch_shape, D)


def _inverse(group: int, pose):
    jax = _require_jax()
    _ensure_pytrees()
    _primitives._ensure_primitives()
    V, D, _, _ = _GROUP_DIMS[group]
    v_2d, batch_shape = _flatten_batch(pose.value, V, "pose.value")
    c_2d, _ = _flatten_batch(pose.carrier, D, "pose.carrier")
    val_2d = _primitives.manifold_unary_p.bind(jax.lax.stop_gradient(v_2d), group=group, op=2)
    car_2d = _primitives.manifold_inverse_car_p.bind(v_2d, c_2d, group=group)
    return val_2d.reshape(*batch_shape, V), car_2d.reshape(*batch_shape, D)


def _act(group: int, pose, point):
    _require_jax()
    import jax.numpy as jnp

    _ensure_pytrees()
    _primitives._ensure_primitives()
    V, D, P, _ = _GROUP_DIMS[group]
    pt = jnp.asarray(point, dtype=pose.value.dtype)
    _check_same_batch(pose.value, pt, "pose and point")
    v_2d, batch_shape = _flatten_batch(pose.value, V, "pose.value")
    c_2d, _ = _flatten_batch(pose.carrier, D, "pose.carrier")
    pt_2d, _ = _flatten_batch(pt, P, "point")
    out_2d = _primitives.manifold_act_p.bind(v_2d, c_2d, pt_2d, group=group)
    return out_2d.reshape(*batch_shape, P)


def _log(group: int, p, other):
    _require_jax()
    import jax.numpy as jnp

    _ensure_pytrees()
    _primitives._ensure_primitives()
    V, D, _, _ = _GROUP_DIMS[group]
    if other is None:
        if group in (0, 1):
            id_val = jnp.concatenate(
                [jnp.ones_like(p.value[..., :1]), jnp.zeros_like(p.value[..., 1:])], axis=-1
            )
        else:
            id_val = jnp.zeros_like(p.value)
        qv_2d, batch_shape = _flatten_batch(id_val, V, "other.value")
        qc_2d = jnp.zeros((qv_2d.shape[0], D), dtype=p.value.dtype)
    else:
        _check_same_batch(p.value, other.value, "p and other")
        qv_2d, batch_shape = _flatten_batch(other.value, V, "other.value")
        qc_2d, _ = _flatten_batch(other.carrier, D, "other.carrier")
    pv_2d, _ = _flatten_batch(p.value, V, "p.value")
    pc_2d, _ = _flatten_batch(p.carrier, D, "p.carrier")
    out_2d = _primitives.manifold_log_p.bind(pv_2d, pc_2d, qv_2d, qc_2d, group=group)
    return out_2d.reshape(*batch_shape, D)


@dataclass(frozen=True)
class SE3:
    """Differentiable SE(3) pose PyTree: `(..., 7)` `(qw, qx, qy, qz, tx, ty, tz)` value + `(..., 6)` carrier."""

    value: Any
    carrier: Any

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.value.shape[:-1])

    @property
    def dtype(self):
        return self.value.dtype

    @staticmethod
    def identity(batch_shape: tuple[int, ...] = (), dtype: Any = None) -> "SE3":
        _require_jax()
        import jax.numpy as jnp

        _ensure_pytrees()
        dt = jnp.float32 if dtype is None else dtype
        val = jnp.concatenate(
            [jnp.ones((*batch_shape, 1), dtype=dt), jnp.zeros((*batch_shape, 6), dtype=dt)],
            axis=-1,
        )
        return SE3(val, jnp.zeros((*batch_shape, 6), dtype=dt))

    @staticmethod
    def from_value(value: Any) -> "SE3":
        jax = _require_jax()
        import jax.numpy as jnp

        _ensure_pytrees()
        arr = jnp.asarray(value)
        dtype_suffix(arr.dtype)
        if arr.ndim == 0 or arr.shape[-1] != 7:
            raise ValueError(f"SE3.from_value: expected last dim 7, got {arr.shape}")
        return SE3(jax.lax.stop_gradient(arr), jnp.zeros((*arr.shape[:-1], 6), dtype=arr.dtype))

    @staticmethod
    def exp(xi: Any) -> "SE3":
        val, car = _decode(0, 0, xi)
        return SE3(val, car)

    @staticmethod
    def from_gram_schmidt(z: Any) -> "SE3":
        val, car = _decode(0, 1, z)
        return SE3(val, car)

    def compose(self, other: "SE3") -> "SE3":
        if not isinstance(other, SE3):
            raise TypeError(f"SE3.compose expects SE3, got {type(other).__name__}")
        val, car = _compose(0, self, other)
        return SE3(val, car)

    __matmul__ = compose

    def integrate(self, xi: Any) -> "SE3":
        return self.compose(SE3.exp(xi))

    def inverse(self) -> "SE3":
        val, car = _inverse(0, self)
        return SE3(val, car)

    def act(self, point: Any) -> Any:
        return _act(0, self, point)


def log6(p: SE3, other: "SE3 | None" = None) -> Any:
    """SE(3) logarithm of `p`, or relative logarithm `log(other^-1 @ p)` when `other` is given."""
    if not isinstance(p, SE3):
        raise TypeError(f"log6 expects SE3, got {type(p).__name__}")
    if other is not None and not isinstance(other, SE3):
        raise TypeError(f"log6 expects other to be SE3 or None, got {type(other).__name__}")
    return _log(0, p, other)


@dataclass(frozen=True)
class SO3:
    """Differentiable SO(3) rotation PyTree: `(..., 4)` `(qw, qx, qy, qz)` value + `(..., 3)` carrier."""

    value: Any
    carrier: Any

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.value.shape[:-1])

    @property
    def dtype(self):
        return self.value.dtype

    @staticmethod
    def identity(batch_shape: tuple[int, ...] = (), dtype: Any = None) -> "SO3":
        _require_jax()
        import jax.numpy as jnp

        _ensure_pytrees()
        dt = jnp.float32 if dtype is None else dtype
        val = jnp.concatenate(
            [jnp.ones((*batch_shape, 1), dtype=dt), jnp.zeros((*batch_shape, 3), dtype=dt)],
            axis=-1,
        )
        return SO3(val, jnp.zeros((*batch_shape, 3), dtype=dt))

    @staticmethod
    def from_value(value: Any) -> "SO3":
        jax = _require_jax()
        import jax.numpy as jnp

        _ensure_pytrees()
        arr = jnp.asarray(value)
        dtype_suffix(arr.dtype)
        if arr.ndim == 0 or arr.shape[-1] != 4:
            raise ValueError(f"SO3.from_value: expected last dim 4, got {arr.shape}")
        return SO3(jax.lax.stop_gradient(arr), jnp.zeros((*arr.shape[:-1], 3), dtype=arr.dtype))

    @staticmethod
    def exp(xi: Any) -> "SO3":
        val, car = _decode(1, 0, xi)
        return SO3(val, car)

    @staticmethod
    def from_gram_schmidt(z: Any) -> "SO3":
        val, car = _decode(1, 1, z)
        return SO3(val, car)

    def compose(self, other: "SO3") -> "SO3":
        if not isinstance(other, SO3):
            raise TypeError(f"SO3.compose expects SO3, got {type(other).__name__}")
        val, car = _compose(1, self, other)
        return SO3(val, car)

    __matmul__ = compose

    def integrate(self, xi: Any) -> "SO3":
        return self.compose(SO3.exp(xi))

    def inverse(self) -> "SO3":
        val, car = _inverse(1, self)
        return SO3(val, car)

    def act(self, point: Any) -> Any:
        return _act(1, self, point)


def log3(p: SO3, other: "SO3 | None" = None) -> Any:
    """SO(3) logarithm of `p`, or relative logarithm `log(other^-1 @ p)` when `other` is given."""
    if not isinstance(p, SO3):
        raise TypeError(f"log3 expects SO3, got {type(p).__name__}")
    if other is not None and not isinstance(other, SO3):
        raise TypeError(f"log3 expects other to be SO3 or None, got {type(other).__name__}")
    return _log(1, p, other)


@dataclass(frozen=True)
class SE2:
    """Differentiable SE(2) planar pose PyTree: `(..., 3)` `(angle, tx, ty)` value + `(..., 3)` carrier."""

    value: Any
    carrier: Any

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.value.shape[:-1])

    @property
    def dtype(self):
        return self.value.dtype

    @staticmethod
    def identity(batch_shape: tuple[int, ...] = (), dtype: Any = None) -> "SE2":
        _require_jax()
        import jax.numpy as jnp

        _ensure_pytrees()
        dt = jnp.float32 if dtype is None else dtype
        val = jnp.zeros((*batch_shape, 3), dtype=dt)
        return SE2(val, jnp.zeros((*batch_shape, 3), dtype=dt))

    @staticmethod
    def from_value(value: Any) -> "SE2":
        jax = _require_jax()
        import jax.numpy as jnp

        _ensure_pytrees()
        arr = jnp.asarray(value)
        dtype_suffix(arr.dtype)
        if arr.ndim == 0 or arr.shape[-1] != 3:
            raise ValueError(f"SE2.from_value: expected last dim 3, got {arr.shape}")
        return SE2(jax.lax.stop_gradient(arr), jnp.zeros((*arr.shape[:-1], 3), dtype=arr.dtype))

    @staticmethod
    def exp(xi: Any) -> "SE2":
        val, car = _decode(2, 0, xi)
        return SE2(val, car)

    @staticmethod
    def from_gram_schmidt(z: Any) -> "SE2":
        val, car = _decode(2, 1, z)
        return SE2(val, car)

    def compose(self, other: "SE2") -> "SE2":
        if not isinstance(other, SE2):
            raise TypeError(f"SE2.compose expects SE2, got {type(other).__name__}")
        val, car = _compose(2, self, other)
        return SE2(val, car)

    __matmul__ = compose

    def integrate(self, xi: Any) -> "SE2":
        return self.compose(SE2.exp(xi))

    def inverse(self) -> "SE2":
        val, car = _inverse(2, self)
        return SE2(val, car)

    def act(self, point: Any) -> Any:
        return _act(2, self, point)


def se2_log(p: SE2, other: "SE2 | None" = None) -> Any:
    """SE(2) logarithm of `p`, or relative logarithm `log(other^-1 @ p)` when `other` is given."""
    if not isinstance(p, SE2):
        raise TypeError(f"se2_log expects SE2, got {type(p).__name__}")
    if other is not None and not isinstance(other, SE2):
        raise TypeError(f"se2_log expects other to be SE2 or None, got {type(other).__name__}")
    return _log(2, p, other)


_KIND_TO_CLASS = {"se3": SE3, "so3": SO3, "se2": SE2}


class Configuration:
    """Carrier-aware configuration `q` registered as a JAX PyTree.

    Supports both functional construction via `Configuration.from_blocks(model, *blocks)` /
    `Configuration.from_q(model, q_array)` and per-body assignment `cfg = Configuration(model);
    cfg["base"] = SE3.exp(xi); cfg["joint"] = theta`.
    """

    __slots__ = ("_model_ref", "_blocks", "_values")

    def __init__(self, model: Any):
        _ensure_pytrees()
        self._model_ref: ModelRef = model if isinstance(model, ModelRef) else get_model_ref(model)
        self._blocks: tuple[Any, ...] | None = None
        self._values: dict[int, Any] | None = {}

    @classmethod
    def _from_raw_blocks(cls, model_ref: ModelRef, blocks: tuple[Any, ...]) -> "Configuration":
        obj = cls.__new__(cls)
        obj._model_ref = model_ref
        obj._blocks = blocks
        obj._values = None
        return obj

    @classmethod
    def from_blocks(cls, model: Any, *blocks: Any) -> "Configuration":
        _require_jax()
        import jax.numpy as jnp

        _ensure_pytrees()
        ref = model if isinstance(model, ModelRef) else get_model_ref(model)
        segments = ref.layout.segments
        if len(blocks) != len(segments):
            raise ValueError(
                f"Configuration.from_blocks expected {len(segments)} blocks for this model, "
                f"got {len(blocks)}"
            )
        checked = []
        for idx, ((m_kind, _q_off, _nq_s, _v_off, nv_s), block) in enumerate(zip(segments, blocks)):
            if m_kind is not None:
                expected_cls = _KIND_TO_CLASS[m_kind]
                if not isinstance(block, expected_cls):
                    raise TypeError(
                        f"block {idx} is a {m_kind!r} joint; expected {expected_cls.__name__}, "
                        f"got {type(block).__name__}"
                    )
                checked.append(block)
            else:
                arr = jnp.asarray(block)
                dtype_suffix(arr.dtype)
                if arr.ndim == 0 or arr.shape[-1] != nv_s:
                    raise ValueError(
                        f"block {idx} must have last dimension {nv_s}, got shape {arr.shape}"
                    )
                checked.append(arr)
        return cls._from_raw_blocks(ref, tuple(checked))

    @classmethod
    def from_q(cls, model: Any, q: Any) -> "Configuration":
        """Build a constant (or trivial-differentiable) Configuration from a `(..., nq)` array."""
        _require_jax()
        import jax.numpy as jnp

        _ensure_pytrees()
        ref = model if isinstance(model, ModelRef) else get_model_ref(model)
        q_arr = jnp.asarray(q)
        dtype_suffix(q_arr.dtype)
        if q_arr.ndim == 0 or q_arr.shape[-1] != ref.nq:
            raise ValueError(
                f"Configuration.from_q: expected last dim {ref.nq}, got {q_arr.shape}"
            )
        blocks = []
        for m_kind, q_off, nq_s, _v_off, _nv_s in ref.layout.segments:
            sl = q_arr[..., q_off : q_off + nq_s]
            if m_kind is not None:
                blocks.append(_KIND_TO_CLASS[m_kind].from_value(sl))
            else:
                blocks.append(sl)
        return cls._from_raw_blocks(ref, tuple(blocks))

    @classmethod
    def _from_assembled(cls, ref: ModelRef, q_val: Any, q_car: Any) -> "Configuration":
        """Build a Configuration from assembled `(..., nq)` value and `(..., nv)` carrier."""
        blocks = []
        for m_kind, q_off, nq_s, v_off, nv_s in ref.layout.segments:
            car_sl = q_car[..., v_off : v_off + nv_s]
            if m_kind is not None:
                val_sl = q_val[..., q_off : q_off + nq_s]
                blocks.append(_KIND_TO_CLASS[m_kind](val_sl, car_sl))
            else:
                blocks.append(car_sl)
        return cls._from_raw_blocks(ref, tuple(blocks))

    @property
    def model_ref(self) -> ModelRef:
        return self._model_ref

    @property
    def layout(self) -> ModelLayout:
        return self._model_ref.layout

    def _resolve_body(self, body: Any) -> int:
        if isinstance(body, str):
            try:
                return self._model_ref.layout.body_names.index(body)
            except ValueError as err:
                raise KeyError(f"no body named {body!r}") from err
        return int(body)

    def _ensure_per_body(self) -> dict[int, Any]:
        if self._values is None:
            q_val, q_car = self.assemble()
            vals: dict[int, Any] = {}
            for body, kind, q_off, nq_i, v_off, nv_i in self._model_ref.layout.bodies:
                car_sl = q_car[..., v_off : v_off + nv_i]
                cls_t = _KIND_TO_CLASS.get(kind)
                vals[body] = (
                    car_sl if cls_t is None else cls_t(q_val[..., q_off : q_off + nq_i], car_sl)
                )
            self._values = vals
            self._blocks = None
        return self._values

    def __setitem__(self, body: Any, value: Any) -> None:
        self._ensure_per_body()[self._resolve_body(body)] = value

    def __getitem__(self, body: Any) -> Any:
        b = self._resolve_body(body)
        if self._values is not None:
            return self._values[b]
        q_val, q_car = self.assemble()
        for owner, kind, q_off, nq_i, v_off, nv_i in self._model_ref.layout.bodies:
            if owner == b:
                car_sl = q_car[..., v_off : v_off + nv_i]
                cls_t = _KIND_TO_CLASS.get(kind)
                return car_sl if cls_t is None else cls_t(q_val[..., q_off : q_off + nq_i], car_sl)
        raise KeyError(body)

    def blocks(self) -> tuple[Any, ...]:
        """Return the segment blocks matching `Configuration.from_blocks`."""
        if self._blocks is not None:
            return self._blocks
        q_val, q_car = self.assemble()
        return Configuration._from_assembled(self._model_ref, q_val, q_car)._blocks

    def select(self, index: int) -> "Configuration":
        """Index along the leading batch axis."""
        new_blocks = []
        for b in self.blocks():
            if isinstance(b, (SE3, SO3, SE2)):
                new_blocks.append(type(b)(b.value[index], b.carrier[index]))
            else:
                new_blocks.append(b[index])
        return Configuration._from_raw_blocks(self._model_ref, tuple(new_blocks))

    def assemble(self) -> tuple[Any, Any]:
        """Return `(q_value (..., nq), q_carrier (..., nv))`."""
        _require_jax()
        import jax.numpy as jnp

        if self._blocks is not None:
            vals, cars = [], []
            for b in self._blocks:
                if isinstance(b, (SE3, SO3, SE2)):
                    vals.append(b.value)
                    cars.append(b.carrier)
                else:
                    vals.append(b)
                    cars.append(b)
            if len(vals) == 1:
                return vals[0], cars[0]
            return jnp.concatenate(vals, axis=-1), jnp.concatenate(cars, axis=-1)

        assert self._values is not None
        vals, cars = [], []
        for body, kind, _q_off, _nq_i, _v_off, nv_i in self._model_ref.layout.bodies:
            if body not in self._values:
                raise ValueError(
                    f"Configuration is missing a value for body {body} "
                    f"({self._model_ref.layout.body_names[body]!r}, a {kind!r} joint)"
                )
            block = self._values[body]
            cls_t = _KIND_TO_CLASS.get(kind)
            if cls_t is not None:
                if not isinstance(block, cls_t):
                    raise TypeError(
                        f"body {body} is a {kind!r} joint; expected {cls_t.__name__}, "
                        f"got {type(block).__name__}"
                    )
                vals.append(block.value)
                cars.append(block.carrier)
            else:
                arr = jnp.asarray(block)
                if arr.ndim == 0 or arr.shape[-1] != nv_i:
                    raise ValueError(
                        f"body {body} must have last dim {nv_i}, got {arr.shape}"
                    )
                vals.append(arr)
                cars.append(arr)
        if len(vals) == 1:
            return vals[0], cars[0]
        return jnp.concatenate(vals, axis=-1), jnp.concatenate(cars, axis=-1)


def _resolve_q(model: Any, q: Any) -> tuple[ModelRef, Any, Any, tuple[int, ...], bool]:
    """Resolve `q` (Configuration or plain array) -> `(ref, q_val_2d, q_car_2d, batch_shape, is_cfg)`."""
    _require_jax()
    import jax.numpy as jnp

    ref = model if isinstance(model, ModelRef) else get_model_ref(model)
    if isinstance(q, Configuration):
        if q.layout != ref.layout:
            raise ValueError("Configuration was built for a different model")
        q_val, q_car = q.assemble()
        dtype_suffix(q_val.dtype)
        batch_shape = q_val.shape[:-1]
        batch_size = 1
        for d in batch_shape:
            batch_size *= d
        return ref, q_val.reshape(batch_size, ref.nq), q_car.reshape(batch_size, ref.nv), batch_shape, True

    if ref.layout.requires_configuration:
        raise TypeError(
            "this model has an se3/so3/se2 joint; q must be an articulus.jax.Configuration "
            "(or wrap a plain array with Configuration.from_q(model, q)), not a plain array"
        )
    q_arr = jnp.asarray(q)
    dtype_suffix(q_arr.dtype)
    if q_arr.ndim == 0 or q_arr.shape[-1] != ref.nq:
        raise ValueError(f"q must have last dimension {ref.nq}, got shape {q_arr.shape}")
    batch_shape = q_arr.shape[:-1]
    batch_size = 1
    for d in batch_shape:
        batch_size *= d
    q_2d = q_arr.reshape(batch_size, ref.nq)
    return ref, q_2d, q_2d, batch_shape, False


def _step_result(ref: ModelRef, is_cfg: bool, q_val_2d, q_car_2d, batch_shape: tuple[int, ...]):
    q_val = q_val_2d.reshape(*batch_shape, ref.nq)
    q_car = q_car_2d.reshape(*batch_shape, ref.nv)
    if is_cfg:
        return Configuration._from_assembled(ref, q_val, q_car)
    return q_car


def _ensure_pytrees() -> None:
    global _PYTREES_REGISTERED
    if _PYTREES_REGISTERED:
        return
    jax = _require_jax()

    for cls in (SE3, SO3, SE2):
        jax.tree_util.register_pytree_node(
            cls,
            lambda obj: ((obj.value, obj.carrier), None),
            lambda _aux, children, _cls=cls: _cls(children[0], children[1]),
        )

    jax.tree_util.register_pytree_node(
        Configuration,
        lambda cfg: (cfg.blocks(), cfg.model_ref),
        lambda ref, children: Configuration._from_raw_blocks(ref, tuple(children)),
    )
    _PYTREES_REGISTERED = True
