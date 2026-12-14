"""Phase 1 tests: SE3, SO3, SE2, and Configuration PyTrees (CPU + CUDA, f32 + f64)."""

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


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "cls,log_fn,D,P,Z",
    [
        (aj.SE3, aj.log6, 6, 3, 9),
        (aj.SO3, aj.log3, 3, 3, 6),
        (aj.SE2, aj.se2_log, 3, 2, 4),
    ],
    ids=["SE3", "SO3", "SE2"],
)
def test_manifold_ops_and_ad(backend, dtype, cls, log_fn, D, P, Z):
    rng = np.random.default_rng(42)
    B = 6
    xi1 = _to_dev(rng.uniform(-0.8, 0.8, (B, D)), backend, dtype)
    xi2 = _to_dev(rng.uniform(-0.8, 0.8, (B, D)), backend, dtype)
    xi3 = _to_dev(rng.uniform(-0.8, 0.8, (B, D)), backend, dtype)
    z_gs = _to_dev(rng.uniform(-1.0, 1.0, (B, Z)) + np.array([1.5] + [0.0] * (Z - 1)), backend, dtype)
    pt = _to_dev(rng.uniform(-1.0, 1.0, (B, P)), backend, dtype)

    @jax.jit
    def pipeline(x1, x2, x3, z, p):
        a = cls.exp(x1)
        b = cls.from_gram_schmidt(z)
        c = cls.exp(x2).inverse()
        d = (a @ b).integrate(x3)
        r_rel = log_fn(d, c)
        r_abs = log_fn(d)
        q_pt = d.act(p)
        return jnp.sum(r_rel**2) + 0.3 * jnp.sum(r_abs**2) + 0.5 * jnp.sum(q_pt**2)

    val = pipeline(xi1, xi2, xi3, z_gs, pt)
    assert np.isfinite(float(val))

    # Forward-mode vs reverse-mode gradient parity on both f32 and f64
    jac_rev = jax.jit(jax.jacrev(pipeline, argnums=(0, 1, 2, 3, 4)))(xi1, xi2, xi3, z_gs, pt)
    jac_fwd = jax.jit(jax.jacfwd(pipeline, argnums=(0, 1, 2, 3, 4)))(xi1, xi2, xi3, z_gs, pt)
    rtol, atol = (1e-4, 1e-4) if dtype == jnp.float32 else (1e-10, 1e-10)
    for gf, gr in zip(jac_fwd, jac_rev):
        np.testing.assert_allclose(np.asarray(gf), np.asarray(gr), rtol=rtol, atol=atol)

    # Finite-difference check in float64
    if dtype == jnp.float64:
        check_grads(pipeline, (xi1, xi2, xi3, z_gs, pt), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_manifold_vmap_and_pytree(backend, dtype):
    rng = np.random.default_rng(7)
    x1 = _to_dev(rng.uniform(-0.7, 0.7, (5, 6)), backend, dtype)
    x2 = _to_dev(rng.uniform(-0.7, 0.7, (5, 6)), backend, dtype)

    # PyTree roundtrip
    pose = aj.SE3.exp(x1)
    leaves, treedef = jax.tree_util.tree_flatten(pose)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    np.testing.assert_allclose(np.asarray(rebuilt.value), np.asarray(pose.value))

    # vmap over unbatched SE3 ops
    def single_op(a, b):
        return aj.log6(a @ b.inverse())

    batched_direct = jax.jit(single_op)(aj.SE3.exp(x1), aj.SE3.exp(x2))
    vmapped = jax.jit(jax.vmap(single_op))(aj.SE3.exp(x1), aj.SE3.exp(x2))
    rtol, atol = (1e-5, 1e-5) if dtype == jnp.float32 else (1e-12, 1e-12)
    np.testing.assert_allclose(np.asarray(vmapped), np.asarray(batched_direct), rtol=rtol, atol=atol)

    # Parity vs articulus.torch if torch is installed
    torch = pytest.importorskip("torch")
    import articulus.torch as at

    t_dtype = torch.float32 if dtype == jnp.float32 else torch.float64
    tx1 = torch.tensor(np.asarray(x1), dtype=t_dtype, requires_grad=True)
    tx2 = torch.tensor(np.asarray(x2), dtype=t_dtype, requires_grad=True)
    t_loss = at.log6(at.SE3.exp(tx1) @ at.SE3.exp(tx2).inverse()).square().sum()
    t_loss.backward()

    j_g1, j_g2 = jax.jit(
        jax.grad(lambda a, b: jnp.sum(aj.log6(aj.SE3.exp(a) @ aj.SE3.exp(b).inverse()) ** 2), argnums=(0, 1))
    )(x1, x2)
    rtol, atol = (1e-4, 1e-4) if dtype == jnp.float32 else (1e-11, 1e-11)
    np.testing.assert_allclose(np.asarray(j_g1), tx1.grad.numpy(), rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(j_g2), tx2.grad.numpy(), rtol=rtol, atol=atol)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_configuration_pytree_and_per_body(backend, dtype):
    model = make_tree(seed=11, floating=True, mimic=True, count=6)
    rng = np.random.default_rng(12)
    q_np = np.stack([arti.random_configuration(model, seed=100 + i) for i in range(4)]).astype(
        np.dtype(dtype)
    )
    q_dev = _to_dev(q_np, backend, dtype)
    v_dev = _to_dev(rng.uniform(-1, 1, (4, model.nv)), backend, dtype)
    a_dev = _to_dev(rng.uniform(-1, 1, (4, model.nv)), backend, dtype)

    # Plain array must raise TypeError on a floating-base model
    with pytest.raises(TypeError, match="Configuration"):
        aj.rnea(model, q_dev, v_dev, a_dev)

    # from_q + PyTree + jit + vmap
    cfg = aj.Configuration.from_q(model, q_dev)
    tau1 = jax.jit(lambda c: aj.rnea(model, c, v_dev, a_dev))(cfg)
    tau2 = jax.jit(jax.vmap(lambda c, v_, a_: aj.rnea(model, c, v_, a_)))(cfg, v_dev, a_dev)
    rtol, atol = (1e-4, 1e-4) if dtype == jnp.float32 else (1e-11, 1e-11)
    np.testing.assert_allclose(np.asarray(tau1), np.asarray(tau2), rtol=rtol, atol=atol)

    # Per-body builder style matches from_q
    cfg2 = aj.Configuration(model)
    for body, kind, q_off, nq_i, _v_off, _nv_i in cfg.layout.bodies:
        sl = q_dev[:, q_off : q_off + nq_i]
        if kind == "se3":
            cfg2[body] = aj.SE3.from_value(sl)
        elif kind == "so3":
            cfg2[body] = aj.SO3.from_value(sl)
        elif kind == "se2":
            cfg2[body] = aj.SE2.from_value(sl)
        else:
            cfg2[body] = sl
    tau3 = jax.jit(lambda c: aj.rnea(model, c, v_dev, a_dev))(cfg2)
    np.testing.assert_allclose(np.asarray(tau3), np.asarray(tau1), rtol=rtol, atol=atol)
