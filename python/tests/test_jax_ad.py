"""Phase 1 tests: JVP, VJP, grad, jacfwd, jacrev, and check_grads across all core dynamics ops."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.test_util import check_grads

import articulus as arti
import articulus.jax as aj
from articulus.jax._ffi import get_model_ref

from conftest import make_tree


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


def _to_dev(arr, backend: str, dtype):
    return jax.device_put(jnp.asarray(arr, dtype=dtype), jax.devices(backend)[0])


def _make_config_from_tangent(model, q0_np, dq_vec):
    """Build a differentiable Configuration at `q0 (+) dq_vec` for end-to-end AD checking."""
    ref = get_model_ref(model)
    blocks = []
    for m_kind, q_off, nq_s, v_off, nv_s in ref.layout.segments:
        q_sl = jnp.asarray(q0_np[..., q_off : q_off + nq_s], dtype=dq_vec.dtype)
        dq_sl = dq_vec[..., v_off : v_off + nv_s]
        if m_kind == "se3":
            blocks.append(aj.SE3.from_value(q_sl).integrate(dq_sl))
        elif m_kind == "so3":
            blocks.append(aj.SO3.from_value(q_sl).integrate(dq_sl))
        elif m_kind == "se2":
            blocks.append(aj.SE2.from_value(q_sl).integrate(dq_sl))
        else:
            blocks.append(q_sl + dq_sl)
    if ref.layout.requires_configuration:
        return aj.Configuration.from_blocks(model, *blocks)
    return blocks[0]


MODELS = [
    ("tree_fixed_mimic", make_tree(seed=1, floating=False, mimic=True, count=5)),
    ("tree_floating_mimic", make_tree(seed=2, floating=True, mimic=True, count=5)),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("model_name,model", MODELS, ids=[m[0] for m in MODELS])
def test_all_dynamics_jacfwd_vs_jacrev_and_fd(backend, dtype, model_name, model):
    rng = np.random.default_rng(77)
    B = 3
    np_dt = np.dtype(dtype)
    q0_np = np.stack([arti.random_configuration(model, seed=20 + i) for i in range(B)]).astype(np_dt)
    dq0 = _to_dev(rng.uniform(-0.1, 0.1, (B, model.nv)), backend, dtype)
    v0 = _to_dev(rng.uniform(-0.8, 0.8, (B, model.nv)), backend, dtype)
    a0 = _to_dev(rng.uniform(-0.8, 0.8, (B, model.nv)), backend, dtype)
    tau0 = _to_dev(rng.uniform(-0.8, 0.8, (B, model.nv)), backend, dtype)
    x0 = _to_dev(rng.uniform(-0.8, 0.8, (B, model.nv)), backend, dtype)
    ext0 = _to_dev(rng.uniform(-0.3, 0.3, (B, model.num_bodies, 6)), backend, dtype)
    w_nv = _to_dev(rng.uniform(-1.0, 1.0, (B, model.nv)), backend, dtype)
    w_mat = _to_dev(rng.uniform(-1.0, 1.0, (B, model.nv, model.nv)), backend, dtype)
    w_b = _to_dev(rng.uniform(-1.0, 1.0, (B,)), backend, dtype)
    dt = 0.01

    def make_q(dq):
        return _make_config_from_tangent(model, q0_np, dq)

    def _step_loss(dq, v, tau, ext):
        qn, vn = aj.step(model, make_q(dq), v, tau, dt, external_forces=ext)
        if isinstance(qn, aj.Configuration):
            # Project manifold blocks via log6/log3/se2_log to scalar loss
            terms = []
            for blk in qn.blocks():
                if isinstance(blk, aj.SE3):
                    terms.append(aj.log6(blk))
                elif isinstance(blk, aj.SO3):
                    terms.append(aj.log3(blk))
                elif isinstance(blk, aj.SE2):
                    terms.append(aj.se2_log(blk))
                else:
                    terms.append(blk)
            q_flat = jnp.concatenate(terms, axis=-1)
        else:
            q_flat = qn
        return jnp.sum(q_flat * w_nv) + 0.7 * jnp.sum(vn * w_nv)

    cases = [
        ("rnea", lambda dq, v, a, ext: jnp.sum(aj.rnea(model, make_q(dq), v, a, external_forces=ext) * w_nv), (dq0, v0, a0, ext0)),
        ("aba", lambda dq, v, t, ext: jnp.sum(aj.aba(model, make_q(dq), v, t, external_forces=ext) * w_nv), (dq0, v0, tau0, ext0)),
        ("crba", lambda dq: jnp.sum(aj.crba(model, make_q(dq)) * w_mat), (dq0,)),
        ("mass_matvec", lambda dq, x: jnp.sum(aj.mass_matvec(model, make_q(dq), x) * w_nv), (dq0, x0)),
        ("inverse_mass_matvec", lambda dq, x: jnp.sum(aj.inverse_mass_matvec(model, make_q(dq), x) * w_nv), (dq0, x0)),
        ("step", _step_loss, (dq0, v0, tau0, ext0)),
        ("nonlinear_effects", lambda dq, v: jnp.sum(aj.nonlinear_effects(model, make_q(dq), v) * w_nv), (dq0, v0)),
        ("nonlinear_effects_ext", lambda dq, v, ext: jnp.sum(aj.nonlinear_effects(model, make_q(dq), v, external_forces=ext) * w_nv), (dq0, v0, ext0)),
        ("generalized_gravity", lambda dq: jnp.sum(aj.generalized_gravity(model, make_q(dq)) * w_nv), (dq0,)),
        ("coriolis_matrix", lambda dq, v: jnp.sum(aj.coriolis_matrix(model, make_q(dq), v) * w_mat), (dq0, v0)),
        ("coriolis_matvec", lambda dq, v, x: jnp.sum(aj.coriolis_matvec(model, make_q(dq), v, x) * w_nv), (dq0, v0, x0)),
        ("coriolis_transpose_matvec", lambda dq, v, x: jnp.sum(aj.coriolis_transpose_matvec(model, make_q(dq), v, x) * w_nv), (dq0, v0, x0)),
        ("potential_energy", lambda dq: jnp.sum(aj.potential_energy(model, make_q(dq)) * w_b), (dq0,)),
        ("kinetic_energy", lambda dq, v: jnp.sum(aj.kinetic_energy(model, make_q(dq), v) * w_b), (dq0, v0)),
    ]

    rtol, atol = (5e-3, 5e-3) if dtype == jnp.float32 else (1e-9, 1e-9)
    for name, fn, args in cases:
        argnums = tuple(range(len(args)))
        g_rev = jax.jit(jax.jacrev(fn, argnums=argnums))(*args)
        g_fwd = jax.jit(jax.jacfwd(fn, argnums=argnums))(*args)
        for idx, (gf, gr) in enumerate(zip(g_fwd, g_rev)):
            np.testing.assert_allclose(
                np.asarray(gf), np.asarray(gr), rtol=rtol, atol=atol,
                err_msg=f"{name} arg {idx} jacfwd vs jacrev mismatch on {backend}/{dtype}/{model_name}",
            )
        if dtype == jnp.float64:
            check_grads(fn, args, order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-4, rtol=1e-4)


def _make_revolute_chain(count=6, mimic=True):
    model = arti.Model()
    model.add_root()
    rng = np.random.default_rng(1234)
    for i in range(count):
        axis = rng.uniform(-1, 1, 3) + np.array([0, 0, 1.5])
        axis /= np.linalg.norm(axis)
        pl = np.eye(4)
        pl[:3, 3] = 0.25 * rng.uniform(-1, 1, 3)
        inertia = arti.Inertia(0.8 + 0.3 * i, 0.05 * rng.uniform(-1, 1, 3), np.eye(3) * 0.02)
        if mimic and i == count - 1:
            model.add_mimic_body(f"j{i}", i, arti.Joint.revolute(axis), pl, 1, 0.6, 0.1, inertia)
        else:
            model.add_body(f"j{i}", i, arti.Joint.revolute(axis), pl, inertia)
    return model


@pytest.mark.parametrize("backend", BACKENDS)
def test_aba_and_rnea_dense_jacobian_vs_articulus_derivatives(backend):
    model = _make_revolute_chain(count=6, mimic=True)
    rng = np.random.default_rng(99)
    q_np = arti.random_configuration(model, seed=55)
    v_np = rng.uniform(-0.8, 0.8, (model.nv,))
    a_np = rng.uniform(-0.8, 0.8, (model.nv,))
    tau_np = rng.uniform(-0.8, 0.8, (model.nv,))

    q = _to_dev(q_np, backend, jnp.float64)
    v = _to_dev(v_np, backend, jnp.float64)
    a = _to_dev(a_np, backend, jnp.float64)
    tau = _to_dev(tau_np, backend, jnp.float64)

    # RNEA dense derivatives
    dtau_dq_ref, dtau_dv_ref, dtau_da_ref = arti.rnea_derivatives(
        model, q_np, v_np, a_np, mass_matrix=True
    )
    for jac_fn in (jax.jacfwd, jax.jacrev):
        jq, jv, ja = jax.jit(jac_fn(lambda q_, v_, a_: aj.rnea(model, q_, v_, a_), argnums=(0, 1, 2)))(
            q, v, a
        )
        np.testing.assert_allclose(np.asarray(jq), dtau_dq_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(jv), dtau_dv_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(ja), dtau_da_ref, rtol=1e-10, atol=1e-10)

    # ABA dense derivatives
    da_dq_ref, da_dv_ref, da_dtau_ref, _ = arti.aba_derivatives(model, q_np, v_np, tau_np)
    for jac_fn in (jax.jacfwd, jax.jacrev):
        jq, jv, jtau = jax.jit(jac_fn(lambda q_, v_, t_: aj.aba(model, q_, v_, t_), argnums=(0, 1, 2)))(
            q, v, tau
        )
        np.testing.assert_allclose(np.asarray(jq), da_dq_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(jv), da_dv_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(jtau), da_dtau_ref, rtol=1e-10, atol=1e-10)
