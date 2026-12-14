"""Phase 1 tests: JAX transformations (jit, vmap, lax.scan BPTT, checkpoint/remat, grad(vmap), vmap(grad))."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.test_util import check_grads

import articulus as arti
import articulus.jax as aj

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


def _make_revolute_chain(count=6):
    model = arti.Model()
    model.add_root()
    rng = np.random.default_rng(777)
    for i in range(count):
        axis = rng.uniform(-1, 1, 3) + np.array([0, 0, 1.5])
        axis /= np.linalg.norm(axis)
        pl = np.eye(4)
        pl[:3, 3] = 0.25 * rng.uniform(-1, 1, 3)
        inertia = arti.Inertia(0.8 + 0.2 * i, 0.05 * rng.uniform(-1, 1, 3), np.eye(3) * 0.02)
        model.add_body(f"j{i}", i, arti.Joint.revolute(axis), pl, inertia)
    return model


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("floating", [False, True], ids=["fixed", "floating"])
def test_lax_scan_bptt_and_remat(backend, dtype, floating):
    """Multi-step rollout + BPTT gradient through lax.scan and jax.checkpoint (remat)."""
    model = make_tree(seed=14, floating=True, mimic=True, count=5) if floating else _make_revolute_chain(6)
    rng = np.random.default_rng(15)
    B = 6
    T = 12
    dt = 0.002
    np_dt = np.dtype(dtype)

    q0_np = np.stack([arti.random_configuration(model, seed=30 + i) for i in range(B)]).astype(np_dt)
    v0 = _to_dev(rng.uniform(-0.3, 0.3, (B, model.nv)), backend, dtype)
    taus = _to_dev(rng.uniform(-0.5, 0.5, (T, B, model.nv)), backend, dtype)

    q0_dev = _to_dev(q0_np, backend, dtype)
    q0 = aj.Configuration.from_q(model, q0_dev) if floating else q0_dev

    def make_rollout(use_remat: bool):
        def step_body(carry, tau_t):
            q_c, v_c = carry
            q_n, v_n = aj.step(model, q_c, v_c, tau_t, dt)
            step_cost = jnp.sum(v_n**2) + 0.1 * jnp.sum(tau_t**2)
            return (q_n, v_n), step_cost

        body = jax.checkpoint(step_body) if use_remat else step_body

        @jax.jit
        def loss(tau_seq):
            (q_end, v_end), costs = jax.lax.scan(body, (q0, v0), tau_seq)
            if floating:
                # Include terminal pose cost via log6/log3/se2_log to verify q_next carrier flow!
                pose_cost = 0.0
                for blk in q_end.blocks():
                    if isinstance(blk, aj.SE3):
                        pose_cost = pose_cost + jnp.sum(aj.log6(blk) ** 2)
                    elif isinstance(blk, aj.SO3):
                        pose_cost = pose_cost + jnp.sum(aj.log3(blk) ** 2)
                    elif isinstance(blk, aj.SE2):
                        pose_cost = pose_cost + jnp.sum(aj.se2_log(blk) ** 2)
                    else:
                        pose_cost = pose_cost + jnp.sum(blk**2)
            else:
                pose_cost = jnp.sum(q_end**2)
            return jnp.sum(costs) + 0.5 * pose_cost + 0.5 * jnp.sum(v_end**2)

        return loss

    loss_plain = make_rollout(False)
    loss_remat = make_rollout(True)

    g_plain = jax.jit(jax.grad(loss_plain))(taus)
    g_remat = jax.jit(jax.grad(loss_remat))(taus)
    rtol, atol = (1e-4, 1e-4) if dtype == jnp.float32 else (1e-11, 1e-11)
    np.testing.assert_allclose(np.asarray(g_plain), np.asarray(g_remat), rtol=rtol, atol=atol)

    # Verify against finite differences in float64 (short horizon T=5 for speed)
    if dtype == jnp.float64:
        taus_short = taus[:5]
        check_grads(loss_plain, (taus_short,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_grad_vmap_and_vmap_grad_compositions(backend, dtype):
    model = _make_revolute_chain(6)
    rng = np.random.default_rng(17)
    B = 8
    np_dt = np.dtype(dtype)
    q_np = np.stack([arti.random_configuration(model, seed=40 + i) for i in range(B)]).astype(np_dt)
    q = _to_dev(q_np, backend, dtype)
    v = _to_dev(rng.uniform(-0.8, 0.8, (B, model.nv)), backend, dtype)
    tau = _to_dev(rng.uniform(-0.8, 0.8, (B, model.nv)), backend, dtype)

    def single_loss(q_i, v_i, tau_i):
        a_i = aj.aba(model, q_i, v_i, tau_i)
        return 0.5 * jnp.sum(a_i**2)

    # grad(sum(vmap(fn))) vs vmap(grad(fn))
    g_grad_vmap = jax.jit(
        jax.grad(lambda q_, v_, t_: jnp.sum(jax.vmap(single_loss)(q_, v_, t_)), argnums=(0, 1, 2))
    )(q, v, tau)
    g_vmap_grad = jax.jit(jax.vmap(jax.grad(single_loss, argnums=(0, 1, 2))))(q, v, tau)

    rtol, atol = (1e-4, 1e-4) if dtype == jnp.float32 else (1e-11, 1e-11)
    for a_, b_ in zip(g_grad_vmap, g_vmap_grad):
        np.testing.assert_allclose(np.asarray(a_), np.asarray(b_), rtol=rtol, atol=atol)
