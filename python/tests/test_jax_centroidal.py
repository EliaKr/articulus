"""Phase 2 tests: centroidal dynamics parity, AD (jacfwd/jacrev/FD), and transformations."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

import articulus as arti
import articulus.batch as ab
import articulus.jax as aj
from conftest import make_tree

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.test_util import check_grads

ASSETS = pathlib.Path(__file__).resolve().parents[2] / "assets" / "urdf"


def _backends():
    backends = ["cpu"]
    if arti.cuda is not None and arti.cuda.is_available():
        try:
            if jax.devices("gpu"):
                backends.append("gpu")
        except RuntimeError:
            pass
    return backends


_DEVICES = _backends()
_DTYPES = [np.float32, np.float64]


def _get_device(platform: str):
    return jax.devices(platform)[0]


def _put(arr, platform: str, dtype):
    return jax.device_put(jnp.asarray(arr, dtype=dtype), _get_device(platform))


def _is_manifold(model) -> bool:
    return any(k in ("se3", "so3", "se2") for k in model.joint_kinds)


def _wrap_q(model, q_arr):
    return aj.Configuration.from_q(model, q_arr) if _is_manifold(model) else q_arr


def _make_model(name: str):
    if name == "tree_fixed_mimic":
        return make_tree(floating=False, mimic=True, seed=19)
    if name == "tree_floating_mimic":
        return make_tree(floating=True, mimic=True, seed=23)
    if name == "panda":
        return arti.load_urdf(str(ASSETS / "panda/panda.urdf"), constrain_mimic_joints=True)
    if name == "go2":
        return arti.load_urdf(str(ASSETS / "go2/go2.urdf"), free_floating_base=True)
    raise ValueError(name)


def _make_config_from_tangent(model, q0_np, dq):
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


@pytest.mark.parametrize("platform", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("model_name", ["tree_fixed_mimic", "tree_floating_mimic", "panda", "go2"])
def test_all_centroidal_ops_parity(model_name, dtype, platform):
    model = _make_model(model_name)
    B = 4
    rng = np.random.default_rng(303)
    ws = ab.BatchWorkspace(model, B, threads=1)
    q_np = np.stack([arti.random_configuration(model, seed=303 + i) for i in range(B)])
    v_np = rng.standard_normal((B, model.nv)) * 0.4
    a_np = rng.standard_normal((B, model.nv)) * 0.4
    x_np = rng.standard_normal((B, model.nv)) * 0.4
    f_np = rng.standard_normal((B, 6)) * 0.4
    tol = 3e-4 if dtype == np.float32 else 1e-10

    q = _wrap_q(model, _put(q_np, platform, dtype))
    v = _put(v_np, platform, dtype)
    a = _put(a_np, platform, dtype)
    x = _put(x_np, platform, dtype)
    f = _put(f_np, platform, dtype)

    h_ref = ab.centroidal_momentum(ws, q_np, v_np)
    _, dh_ref = ab.centroidal_momentum_time_variation(ws, q_np, v_np, a_np)
    A_ref = ab.centroidal_map(ws, q_np)
    As_ref, Ig_ref, hs_ref = ab.centroidal_map(ws, q_np, v_np)
    Amv_ref = ab.centroidal_map_matvec(ws, q_np, x_np)
    Atmv_ref = ab.centroidal_map_transpose_matvec(ws, q_np, f_np)
    dA_ref = ab.centroidal_map_time_variation(ws, q_np, v_np)
    dAmv_ref = ab.centroidal_map_time_variation_matvec(ws, q_np, v_np, x_np)
    dAtmv_ref = ab.centroidal_map_time_variation_transpose_matvec(ws, q_np, v_np, f_np)

    h = jax.jit(lambda q, v: aj.centroidal_momentum(model, q, v))(q, v)
    dh = jax.jit(lambda q, v, a: aj.centroidal_momentum_time_variation(model, q, v, a))(q, v, a)
    A = jax.jit(lambda q: aj.centroidal_map(model, q))(q)
    As, Ig, hs = jax.jit(lambda q, v: aj.centroidal_map(model, q, v))(q, v)
    Amv = jax.jit(lambda q, x: aj.centroidal_map_matvec(model, q, x))(q, x)
    Atmv = jax.jit(lambda q, f: aj.centroidal_map_transpose_matvec(model, q, f))(q, f)
    dA = jax.jit(lambda q, v: aj.centroidal_map_time_variation(model, q, v))(q, v)
    dAmv = jax.jit(lambda q, v, x: aj.centroidal_map_time_variation_matvec(model, q, v, x))(q, v, x)
    dAtmv = jax.jit(lambda q, v, f: aj.centroidal_map_time_variation_transpose_matvec(model, q, v, f))(q, v, f)

    np.testing.assert_allclose(np.asarray(h), h_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(dh), dh_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(A), A_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(As), As_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(Ig), Ig_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(hs), hs_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(Amv), Amv_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(Atmv), Atmv_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(dA), dA_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(dAmv), dAmv_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(dAtmv), dAtmv_ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("platform", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("model_name", ["tree_fixed_mimic", "tree_floating_mimic"])
def test_all_centroidal_ad_jacfwd_jacrev_and_fd(model_name, dtype, platform):
    model = _make_model(model_name)
    B = 2
    rng = np.random.default_rng(404)
    q0_np = np.stack([arti.random_configuration(model, seed=404 + i) for i in range(B)])
    v0_np = rng.standard_normal((B, model.nv)) * 0.4
    a0_np = rng.standard_normal((B, model.nv)) * 0.4
    x0_np = rng.standard_normal((B, model.nv)) * 0.4
    f0_np = rng.standard_normal((B, 6)) * 0.4

    dq0 = _put(np.zeros((B, model.nv)), platform, dtype)
    v0 = _put(v0_np, platform, dtype)
    a0 = _put(a0_np, platform, dtype)
    x0 = _put(x0_np, platform, dtype)
    f0 = _put(f0_np, platform, dtype)

    w6 = _put(rng.standard_normal((B, 6)), platform, dtype)
    wnv = _put(rng.standard_normal((B, model.nv)), platform, dtype)
    wA = _put(rng.standard_normal((B, 6, model.nv)), platform, dtype)
    wI = _put(rng.standard_normal((B, 6, 6)), platform, dtype)

    make_q = lambda dq: _make_config_from_tangent(model, q0_np, dq)

    cases = [
        ("centroidal_momentum", lambda dq, v: jnp.sum(aj.centroidal_momentum(model, make_q(dq), v) * w6), (dq0, v0)),
        ("centroidal_momentum_time_variation", lambda dq, v, a: jnp.sum(aj.centroidal_momentum_time_variation(model, make_q(dq), v, a) * w6), (dq0, v0, a0)),
        ("centroidal_map", lambda dq: jnp.sum(aj.centroidal_map(model, make_q(dq)) * wA), (dq0,)),
        ("centroidal_map_state", lambda dq, v: (
            lambda A, I, h: jnp.sum(A * wA) + jnp.sum(I * wI) + jnp.sum(h * w6)
        )(*aj.centroidal_map(model, make_q(dq), v)), (dq0, v0)),
        ("centroidal_map_matvec", lambda dq, x: jnp.sum(aj.centroidal_map_matvec(model, make_q(dq), x) * w6), (dq0, x0)),
        ("centroidal_map_transpose_matvec", lambda dq, f: jnp.sum(aj.centroidal_map_transpose_matvec(model, make_q(dq), f) * wnv), (dq0, f0)),
        ("centroidal_map_time_variation", lambda dq, v: jnp.sum(aj.centroidal_map_time_variation(model, make_q(dq), v) * wA), (dq0, v0)),
        ("centroidal_map_time_variation_matvec", lambda dq, v, x: jnp.sum(aj.centroidal_map_time_variation_matvec(model, make_q(dq), v, x) * w6), (dq0, v0, x0)),
        ("centroidal_map_time_variation_transpose_matvec", lambda dq, v, f: jnp.sum(aj.centroidal_map_time_variation_transpose_matvec(model, make_q(dq), v, f) * wnv), (dq0, v0, f0)),
    ]

    tol = 2e-3 if dtype == np.float32 else 1e-8
    for name, fn, args in cases:
        argnums = tuple(range(len(args)))
        g_fwd = jax.jit(jax.jacfwd(fn, argnums=argnums))(*args)
        g_rev = jax.jit(jax.jacrev(fn, argnums=argnums))(*args)
        for i, (gf, gr) in enumerate(zip(g_fwd, g_rev)):
            np.testing.assert_allclose(
                np.asarray(gf), np.asarray(gr), atol=tol, rtol=tol,
                err_msg=f"{name} arg {i} jacfwd vs jacrev mismatch",
            )
        if dtype == np.float64:
            check_grads(fn, args, order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-4, rtol=1e-4)
