"""Shared JAX test helpers for articulus Python tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import articulus as arti
import articulus.jax as aj
from conftest import ASSETS, make_tree, sample_q


def clear_caches(*caches: dict) -> None:
    """Clear local test model caches and articulus.jax traced-object cache."""
    for cache in caches:
        cache.clear()
    aj.clear_traced_objects_cache()


def backends() -> list[str]:
    result = ["cpu"]
    if arti.cuda is not None and arti.cuda.is_available():
        try:
            if jax.devices("gpu"):
                result.append("gpu")
        except RuntimeError:
            pass
    return result


def get_device(platform: str):
    return jax.devices(platform)[0]


def put(arr, platform: str, dtype):
    return jax.device_put(jnp.asarray(arr, dtype=dtype), get_device(platform))


def is_manifold(model) -> bool:
    return any(k in ("se3", "so3", "se2") for k in model.joint_kinds)


def wrap_q(model, q_arr):
    if aj._ffi.get_model_ref(model).layout.requires_configuration:
        return aj.Configuration.from_q(model, q_arr)
    return q_arr


def make_standard_model(name: str, *, fixed_seed: int = 11, floating_seed: int = 17):
    if name == "tree_fixed_mimic":
        return make_tree(floating=False, mimic=True, seed=fixed_seed)
    if name == "tree_floating_mimic":
        return make_tree(floating=True, mimic=True, seed=floating_seed)
    if name == "panda":
        return arti.load_urdf(str(ASSETS / "panda/panda.urdf"), constrain_mimic_joints=True)
    if name == "go2":
        return arti.load_urdf(str(ASSETS / "go2/go2.urdf"), free_floating_base=True)
    raise ValueError(name)


def make_config_from_tangent(model, q0_np, dq):
    """Build a differentiable Configuration at `q0 (+) dq` for end-to-end AD checking."""
    ref = aj._ffi.get_model_ref(model)
    blocks = []
    for kind, q_off, nq_s, v_off, nv_s in ref.layout.segments:
        q_sl = jnp.asarray(q0_np[..., q_off : q_off + nq_s], dtype=dq.dtype)
        dq_sl = dq[..., v_off : v_off + nv_s]
        if kind == "se3":
            blocks.append(aj.SE3.from_value(q_sl).integrate(dq_sl))
        elif kind == "so3":
            blocks.append(aj.SO3.from_value(q_sl).integrate(dq_sl))
        elif kind == "se2":
            blocks.append(aj.SE2.from_value(q_sl).integrate(dq_sl))
        else:
            blocks.append(q_sl + dq_sl)
    if not ref.layout.requires_configuration:
        return blocks[0] if len(blocks) == 1 else jnp.concatenate(blocks, axis=-1)
    return aj.Configuration.from_blocks(model, *blocks)
