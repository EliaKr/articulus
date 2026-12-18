"""Tests for on-the-fly CUDA multi-regime configuration across Python, PyTorch, and JAX."""

from __future__ import annotations

import numpy as np
import pytest

import articulus as arti


cu = getattr(arti, "cuda", None)
pytestmark = pytest.mark.skipif(
    cu is None or not cu.is_available(),
    reason="built without CUDA support or no CUDA device available",
)


def _make_revolute_chain(count: int = 8) -> arti.Model:
    model = arti.Model()
    model.add_root()
    parent = 0
    for i in range(count):
        axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([0.0, 1.0, 0.0])
        placement = np.eye(4)
        placement[2, 3] = 0.25
        inertia = arti.Inertia(1.0, np.array([0.0, 0.0, 0.12]), np.eye(3) * 0.02)
        parent = model.add_body(f"link_{i}", parent, arti.Joint.revolute(axis), placement, inertia)
    return model


def test_cuda_batch_and_global_regime_config():
    model = _make_revolute_chain(8)
    dmodel = cu.DeviceModel(model)

    try:
        # Per-batch constructor kwargs + properties
        batch = cu.Batch(
            dmodel,
            model,
            batch_size=8,
            regime="auto",
            cooperative_batch_limit=4,
            cooperative_block_threads=128,
        )
        assert batch.regime == "auto"
        assert batch.cooperative_batch_limit == 4
        assert batch.cooperative_block_threads == 128

        rng = np.random.default_rng(0)
        q = rng.uniform(-0.5, 0.5, (8, model.nq))
        v = rng.uniform(-0.5, 0.5, (8, model.nv))
        tau = rng.uniform(-0.5, 0.5, (8, model.nv))
        batch.upload(q=q, v=v, tau=tau)

        a_ref = cu.aba(batch)

        for regime, limit, bthreads in [
            ("thread", 0, 0),
            ("warp", 0, 0),
            ("block", 0, 64),
            ("block", 0, 128),
            ("auto", 1, 0),
            ("auto", 4096, 128),
        ]:
            batch.regime = regime
            batch.cooperative_batch_limit = limit
            batch.cooperative_block_threads = bthreads
            assert batch.regime == regime
            assert batch.cooperative_batch_limit == limit
            assert batch.cooperative_block_threads == bthreads
            np.testing.assert_allclose(cu.aba(batch), a_ref, rtol=1e-11, atol=1e-11)

        with pytest.raises(ValueError):
            batch.cooperative_batch_limit = -1
        with pytest.raises(ValueError):
            batch.cooperative_block_threads = -1

        # Process-wide default config
        cu.set_regime_config(regime="warp", cooperative_batch_limit=512, cooperative_block_threads=96)
        assert cu.get_regime_config() == {
            "regime": "warp",
            "cooperative_batch_limit": 512,
            "cooperative_block_threads": 96,
        }
        cu.reset_regime_config()
        assert cu.get_regime_config() == {
            "regime": "auto",
            "cooperative_batch_limit": 0,
            "cooperative_block_threads": 0,
        }
    finally:
        cu.reset_regime_config()


def test_torch_cuda_regime_on_the_fly():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available in PyTorch")
    import articulus.torch as at

    model = _make_revolute_chain(8).to_float32()
    rng = np.random.default_rng(1)
    q = torch.tensor(rng.uniform(-0.5, 0.5, (8, model.nq)), device="cuda", dtype=torch.float32)
    v = torch.tensor(rng.uniform(-0.5, 0.5, (8, model.nv)), device="cuda", dtype=torch.float32)
    tau = torch.tensor(rng.uniform(-0.5, 0.5, (8, model.nv)), device="cuda", dtype=torch.float32)

    try:
        at.reset_cuda_regime()
        ref = at.aba(model, q, v, tau).cpu().numpy()

        for regime, limit, bthreads in [
            ("thread", 0, 0),
            ("warp", 0, 0),
            ("block", 0, 128),
            ("auto", 1, 0),
            ("auto", 4096, 64),
        ]:
            at.set_cuda_regime(
                regime=regime,
                cooperative_batch_limit=limit,
                cooperative_block_threads=bthreads,
            )
            assert at.get_cuda_regime() == {
                "regime": regime,
                "cooperative_batch_limit": limit,
                "cooperative_block_threads": bthreads,
            }
            out = at.aba(model, q, v, tau).cpu().numpy()
            np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
    finally:
        at.reset_cuda_regime()


def test_jax_cuda_regime_on_the_fly():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    if not any(d.platform == "gpu" for d in jax.devices()):
        pytest.skip("no CUDA device available in JAX")
    import articulus.jax as aj

    model = _make_revolute_chain(8).to_float32()
    rng = np.random.default_rng(2)
    q = jnp.asarray(rng.uniform(-0.5, 0.5, (8, model.nq)), dtype=jnp.float32)
    v = jnp.asarray(rng.uniform(-0.5, 0.5, (8, model.nv)), dtype=jnp.float32)
    tau = jnp.asarray(rng.uniform(-0.5, 0.5, (8, model.nv)), dtype=jnp.float32)
    fn = jax.jit(lambda q_, v_, tau_: aj.aba(model, q_, v_, tau_))

    try:
        aj.reset_cuda_regime()
        ref = np.asarray(fn(q, v, tau))

        for regime, limit, bthreads in [
            ("thread", 0, 0),
            ("warp", 0, 0),
            ("block", 0, 128),
            ("auto", 1, 0),
            ("auto", 4096, 64),
        ]:
            aj.set_cuda_regime(
                regime=regime,
                cooperative_batch_limit=limit,
                cooperative_block_threads=bthreads,
            )
            assert aj.get_cuda_regime() == {
                "regime": regime,
                "cooperative_batch_limit": limit,
                "cooperative_block_threads": bthreads,
            }
            out = np.asarray(fn(q, v, tau))
            np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
    finally:
        aj.reset_cuda_regime()
