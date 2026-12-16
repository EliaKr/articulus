"""Phase 1 tests: Primal parity of all core dynamics ops vs articulus.batch (CPU + CUDA, f32 + f64)."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import articulus as arti
import articulus.jax as aj

from conftest import make_tree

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


BACKENDS = _backends()
DTYPES = [jnp.float32, jnp.float64]


def _load_models():
    models = [
        ("tree_fixed", make_tree(seed=1, floating=False, mimic=False, count=6)),
        ("tree_floating_mimic", make_tree(seed=2, floating=True, mimic=True, count=6)),
    ]
    if arti.has_urdf:
        for name, rel, fb in [
            ("panda", "panda/panda.urdf", False),
            ("go2", "go2/go2.urdf", True),
            ("g1", "g1/g1_23dof.urdf", True),
        ]:
            path = ASSETS / rel
            if path.exists():
                models.append(
                    (name, arti.load_urdf(str(path), free_floating_base=fb, constrain_mimic_joints=True))
                )
    return models


MODELS = _load_models()


def _to_dev(arr, backend: str, dtype):
    return jax.device_put(jnp.asarray(arr, dtype=dtype), jax.devices(backend)[0])


def _wrap_q(model, q_dev):
    if any(k in ("se3", "so3", "se2") for k in model.joint_kinds):
        return aj.Configuration.from_q(model, q_dev)
    return q_dev


def _prec_model_and_ws(model, batch_size, dtype):
    is_f32 = dtype == jnp.float32
    m = model.to_float32() if is_f32 else model
    ws_cls = arti.batch.BatchWorkspace32 if is_f32 else arti.batch.BatchWorkspace
    return m, ws_cls(m, batch_size, threads=1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("model_name,model", MODELS, ids=[m[0] for m in MODELS])
def test_all_phase1_dynamics_parity(backend, dtype, model_name, model):
    rng = np.random.default_rng(123)
    B = 8
    np_dt = np.dtype(dtype)
    q_np = np.stack([arti.random_configuration(model, seed=10 + i) for i in range(B)]).astype(np_dt)
    v_np = rng.uniform(-1.0, 1.0, (B, model.nv)).astype(np_dt)
    a_np = rng.uniform(-1.0, 1.0, (B, model.nv)).astype(np_dt)
    tau_np = rng.uniform(-1.0, 1.0, (B, model.nv)).astype(np_dt)
    x_np = rng.uniform(-1.0, 1.0, (B, model.nv)).astype(np_dt)
    ext_np = rng.uniform(-0.3, 0.3, (B, model.num_bodies, 6)).astype(np_dt)
    dt = 0.005

    m_ref, ws = _prec_model_and_ws(model, B, dtype)

    q = _wrap_q(model, _to_dev(q_np, backend, dtype))
    v = _to_dev(v_np, backend, dtype)
    a = _to_dev(a_np, backend, dtype)
    tau = _to_dev(tau_np, backend, dtype)
    x = _to_dev(x_np, backend, dtype)
    ext = _to_dev(ext_np, backend, dtype)

    rtol, atol = (2e-4, 2e-4) if dtype == jnp.float32 else (1e-10, 1e-10)

    # rnea (plain + ext)
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_, v_, a_: aj.rnea(model, q_, v_, a_))(q, v, a)),
        arti.batch.rnea(ws, q_np, v_np, a_np),
        rtol=rtol, atol=atol,
    )
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_, v_, a_, e_: aj.rnea(model, q_, v_, a_, external_forces=e_))(q, v, a, ext)),
        arti.batch.rnea(ws, q_np, v_np, a_np, external_forces=ext_np),
        rtol=rtol, atol=atol,
    )

    # aba (plain + ext)
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_, v_, t_: aj.aba(model, q_, v_, t_))(q, v, tau)),
        arti.batch.aba(ws, q_np, v_np, tau_np),
        rtol=rtol, atol=atol,
    )
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_, v_, t_, e_: aj.aba(model, q_, v_, t_, external_forces=e_))(q, v, tau, ext)),
        arti.batch.aba(ws, q_np, v_np, tau_np, external_forces=ext_np),
        rtol=rtol, atol=atol,
    )

    # crba
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_: aj.crba(model, q_))(q)),
        arti.batch.crba(ws, q_np),
        rtol=rtol, atol=atol,
    )

    # mass_matvec & inverse_mass_matvec
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_, x_: aj.mass_matvec(model, q_, x_))(q, x)),
        arti.batch.mass_matvec(ws, q_np, x_np),
        rtol=rtol, atol=atol,
    )
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_, x_: aj.inverse_mass_matvec(model, q_, x_))(q, x)),
        arti.batch.inverse_mass_matvec(ws, q_np, x_np),
        rtol=rtol, atol=atol,
    )

    # step (plain + ext)
    qn_j, vn_j = jax.jit(lambda q_, v_, t_: aj.step(model, q_, v_, t_, dt))(q, v, tau)
    qn_ref, vn_ref = arti.batch.step(ws, q_np, v_np, tau_np, dt)
    qn_j_val = qn_j.assemble()[0] if isinstance(qn_j, aj.Configuration) else qn_j
    np.testing.assert_allclose(np.asarray(qn_j_val), qn_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(vn_j), vn_ref, rtol=rtol, atol=atol)

    qn_je, vn_je = jax.jit(lambda q_, v_, t_, e_: aj.step(model, q_, v_, t_, dt, external_forces=e_))(
        q, v, tau, ext
    )
    qn_ref_e, vn_ref_e = arti.batch.step(ws, q_np, v_np, tau_np, dt, external_forces=ext_np)
    qn_je_val = qn_je.assemble()[0] if isinstance(qn_je, aj.Configuration) else qn_je
    np.testing.assert_allclose(np.asarray(qn_je_val), qn_ref_e, rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(vn_je), vn_ref_e, rtol=rtol, atol=atol)

    # nonlinear_effects (plain + ext)
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_, v_: aj.nonlinear_effects(model, q_, v_))(q, v)),
        arti.batch.nonlinear_effects(ws, q_np, v_np),
        rtol=rtol, atol=atol,
    )
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_, v_, e_: aj.nonlinear_effects(model, q_, v_, external_forces=e_))(q, v, ext)),
        arti.batch.nonlinear_effects(ws, q_np, v_np, external_forces=ext_np),
        rtol=rtol, atol=atol,
    )

    # generalized_gravity
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_: aj.generalized_gravity(model, q_))(q)),
        arti.batch.generalized_gravity(ws, q_np),
        rtol=rtol, atol=atol,
    )

    # coriolis_matrix, coriolis_matvec, coriolis_transpose_matvec
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_, v_: aj.coriolis_matrix(model, q_, v_))(q, v)),
        arti.batch.coriolis_matrix(ws, q_np, v_np),
        rtol=rtol, atol=atol,
    )
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_, v_, x_: aj.coriolis_matvec(model, q_, v_, x_))(q, v, x)),
        arti.batch.coriolis_matvec(ws, q_np, v_np, x_np),
        rtol=rtol, atol=atol,
    )
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_, v_, x_: aj.coriolis_transpose_matvec(model, q_, v_, x_))(q, v, x)),
        arti.batch.coriolis_transpose_matvec(ws, q_np, v_np, x_np),
        rtol=rtol, atol=atol,
    )

    # potential_energy & kinetic_energy
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_: aj.potential_energy(model, q_))(q)),
        arti.batch.potential_energy(ws, q_np),
        rtol=rtol, atol=atol,
    )
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda q_, v_: aj.kinetic_energy(model, q_, v_))(q, v)),
        arti.batch.kinetic_energy(ws, q_np, v_np),
        rtol=rtol, atol=atol,
    )

    # inverse_mass_matrix
    Minv_j = np.asarray(jax.jit(lambda q_: aj.inverse_mass_matrix(model, q_))(q))
    Minv_ref = arti.batch.inverse_mass_matrix(ws, q_np)
    np.testing.assert_allclose(Minv_j, Minv_ref, rtol=rtol, atol=atol)
    M_j = np.asarray(jax.jit(lambda q_: aj.crba(model, q_))(q))
    np.testing.assert_allclose(
        M_j @ Minv_j,
        np.broadcast_to(np.eye(model.nv), M_j.shape),
        rtol=rtol,
        atol=atol,
    )
