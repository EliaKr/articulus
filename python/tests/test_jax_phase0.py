"""Phase 0 tests: XLA FFI infrastructure, HandleRegistry, WorkspacePool, and rnea (CPU + CUDA, f32 + f64)."""

from __future__ import annotations

import concurrent.futures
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


def _device_for(backend: str):
    return jax.devices(backend)[0]


def _to_device(arr, backend: str, dtype):
    return jax.device_put(jnp.asarray(arr, dtype=dtype), _device_for(backend))


def _ref_rnea(model, q, v, a, external_forces=None):
    batch = q.shape[0]
    if batch == 0:
        return np.empty((0, model.nv), dtype=q.dtype)
    m = model.to_float32() if q.dtype == np.float32 and type(model).__name__ == "Model" else (
        model.to_float64() if q.dtype == np.float64 and type(model).__name__ == "Model32" else model
    )
    ws_cls = arti.batch.BatchWorkspace32 if q.dtype == np.float32 else arti.batch.BatchWorkspace
    ws = ws_cls(m, batch, threads=1)
    if external_forces is None:
        return arti.batch.rnea(ws, q, v, a)
    return arti.batch.rnea(ws, q, v, a, external_forces=external_forces)


def _sample_inputs(model, batch_shape, dtype, seed=0, with_ext=False):
    rng = np.random.default_rng(seed)
    np_dtype = np.dtype(dtype)
    total = int(np.prod(batch_shape)) if batch_shape else 1
    q = np.stack([arti.random_configuration(model, seed=seed + i) for i in range(max(total, 1))], axis=0)
    if total == 0:
        q = q[:0]
    q = q.reshape(*batch_shape, model.nq).astype(np_dtype)
    v = rng.uniform(-1.0, 1.0, (*batch_shape, model.nv)).astype(np_dtype)
    a = rng.uniform(-1.0, 1.0, (*batch_shape, model.nv)).astype(np_dtype)
    ext = None
    if with_ext:
        ext = rng.uniform(-0.5, 0.5, (*batch_shape, model.num_bodies, 6)).astype(np_dtype)
    return q, v, a, ext


def _load_models():
    models = [
        ("tree_fixed", make_tree(seed=1, floating=False, mimic=False, count=6)),
        ("tree_floating_mimic", make_tree(seed=2, floating=True, mimic=True, count=6)),
    ]
    if arti.has_urdf:
        for name, rel in [("panda", "panda/panda.urdf"), ("go2", "go2/go2.urdf")]:
            path = ASSETS / rel
            if path.exists():
                models.append((name, arti.load_urdf(str(path), free_floating_base=(name == "go2"), constrain_mimic_joints=True)))
    return models


MODELS = _load_models()


def _wrap_q(model, q_dev):
    if any(k in ("se3", "so3", "se2") for k in model.joint_kinds):
        return aj.Configuration.from_q(model, q_dev)
    return q_dev


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("model_name,model", MODELS, ids=[m[0] for m in MODELS])
@pytest.mark.parametrize("batch_shape", [(), (1,), (16,), (3, 4)])
def test_rnea_parity(backend, dtype, model_name, model, batch_shape):
    q_np, v_np, a_np, ext_np = _sample_inputs(model, batch_shape, dtype, seed=10, with_ext=True)
    flat_b = int(np.prod(batch_shape)) if batch_shape else 1
    ref_no_ext = _ref_rnea(
        model, q_np.reshape(flat_b, model.nq), v_np.reshape(flat_b, model.nv), a_np.reshape(flat_b, model.nv)
    ).reshape(*batch_shape, model.nv)
    ref_ext = _ref_rnea(
        model,
        q_np.reshape(flat_b, model.nq),
        v_np.reshape(flat_b, model.nv),
        a_np.reshape(flat_b, model.nv),
        ext_np.reshape(flat_b, model.num_bodies, 6),
    ).reshape(*batch_shape, model.nv)

    q = _wrap_q(model, _to_device(q_np, backend, dtype))
    v = _to_device(v_np, backend, dtype)
    a = _to_device(a_np, backend, dtype)
    ext = _to_device(ext_np, backend, dtype)

    fn = jax.jit(lambda q_, v_, a_: aj.rnea(model, q_, v_, a_))
    fn_ext = jax.jit(lambda q_, v_, a_, e_: aj.rnea(model, q_, v_, a_, external_forces=e_))

    tau = np.asarray(fn(q, v, a))
    tau_ext = np.asarray(fn_ext(q, v, a, ext))

    rtol, atol = (1e-4, 1e-4) if dtype == jnp.float32 else (1e-11, 1e-11)
    assert tau.shape == (*batch_shape, model.nv)
    assert tau.dtype == np.dtype(dtype)
    np.testing.assert_allclose(tau, ref_no_ext, rtol=rtol, atol=atol)
    np.testing.assert_allclose(tau_ext, ref_ext, rtol=rtol, atol=atol)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_rnea_batch_zero(backend, dtype):
    model = make_tree(seed=3, floating=True, mimic=True, count=5)
    q = _wrap_q(model, _to_device(np.empty((0, model.nq), dtype=np.dtype(dtype)), backend, dtype))
    v = _to_device(np.empty((0, model.nv), dtype=np.dtype(dtype)), backend, dtype)
    a = _to_device(np.empty((0, model.nv), dtype=np.dtype(dtype)), backend, dtype)
    tau = jax.jit(lambda q_, v_, a_: aj.rnea(model, q_, v_, a_))(q, v, a)
    assert tau.shape == (0, model.nv)
    assert tau.dtype == dtype


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_rnea_aliased_inputs(backend, dtype):
    model = make_tree(seed=4, floating=False, mimic=False, count=6)
    q_np, _, _, _ = _sample_inputs(model, (8,), dtype, seed=20)
    z_np = np.zeros((8, model.nv), dtype=np.dtype(dtype))
    ref = _ref_rnea(model, q_np, z_np, z_np)

    q = _wrap_q(model, _to_device(q_np, backend, dtype))
    z = _to_device(z_np, backend, dtype)
    tau = np.asarray(jax.jit(lambda q_, z_: aj.rnea(model, q_, z_, z_))(q, z))
    rtol, atol = (1e-4, 1e-4) if dtype == jnp.float32 else (1e-11, 1e-11)
    np.testing.assert_allclose(tau, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_rnea_vmap_and_nested_vmap(backend, dtype):
    model = make_tree(seed=5, floating=True, mimic=True, count=5)
    q_np, v_np, a_np, ext_np = _sample_inputs(model, (4, 6), dtype, seed=30, with_ext=True)
    ref = _ref_rnea(
        model,
        q_np.reshape(24, model.nq),
        v_np.reshape(24, model.nv),
        a_np.reshape(24, model.nv),
        ext_np.reshape(24, model.num_bodies, 6),
    ).reshape(4, 6, model.nv)

    q = _wrap_q(model, _to_device(q_np, backend, dtype))
    v = _to_device(v_np, backend, dtype)
    a = _to_device(a_np, backend, dtype)
    ext = _to_device(ext_np, backend, dtype)

    # Single vmap over leading axis of batched arrays
    vmapped = jax.jit(jax.vmap(lambda q_, v_, a_, e_: aj.rnea(model, q_, v_, a_, external_forces=e_)))
    out1 = np.asarray(vmapped(q, v, a, ext))

    # Nested vmap down to unbatched vectors
    nested = jax.jit(
        jax.vmap(jax.vmap(lambda q_, v_, a_, e_: aj.rnea(model, q_, v_, a_, external_forces=e_)))
    )
    out2 = np.asarray(nested(q, v, a, ext))

    # Mixed in_axes=(None, 0, None)
    q0 = _wrap_q(model, _to_device(q_np[0], backend, dtype))
    a0 = _to_device(a_np[0], backend, dtype)
    mixed = jax.jit(jax.vmap(lambda q_, v_, a_: aj.rnea(model, q_, v_, a_), in_axes=(None, 0, None)))
    out_mixed = np.asarray(mixed(q0, v, a0))
    ref_mixed = _ref_rnea(
        model,
        np.broadcast_to(q_np[0:1], (4, 6, model.nq)).reshape(24, model.nq),
        v_np.reshape(24, model.nv),
        np.broadcast_to(a_np[0:1], (4, 6, model.nv)).reshape(24, model.nv),
    ).reshape(4, 6, model.nv)

    rtol, atol = (1e-4, 1e-4) if dtype == jnp.float32 else (1e-11, 1e-11)
    np.testing.assert_allclose(out1, ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out2, ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out_mixed, ref_mixed, rtol=rtol, atol=atol)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_rnea_lax_scan(backend, dtype):
    """Multi-step lax.scan exercises XLA loop compilation and CUDA command buffers."""
    model = make_tree(seed=6, floating=False, mimic=True, count=6)
    q_np, v_np, a_np, _ = _sample_inputs(model, (12,), dtype, seed=40)
    q = _wrap_q(model, _to_device(q_np, backend, dtype))
    v = _to_device(v_np, backend, dtype)
    a = _to_device(a_np, backend, dtype)

    @jax.jit
    def scan_fn(q0, v0, a0):
        def body(carry, _):
            q_c, v_c = carry
            tau = aj.rnea(model, q_c, v_c, a0)
            v_next = v_c + jnp.asarray(1e-3, dtype=dtype) * tau
            return (q_c, v_next), tau

        (_, v_final), taus = jax.lax.scan(body, (q0, v0), None, length=15)
        return v_final, taus

    v_final, taus = scan_fn(q, v, a)
    assert taus.shape == (15, 12, model.nv)
    assert np.all(np.isfinite(np.asarray(taus)))

    # Verify first step matches reference
    ref0 = _ref_rnea(model, q_np, v_np, a_np)
    rtol, atol = (1e-4, 1e-4) if dtype == jnp.float32 else (1e-11, 1e-11)
    np.testing.assert_allclose(np.asarray(taus[0]), ref0, rtol=rtol, atol=atol)


@pytest.mark.parametrize("backend", BACKENDS)
def test_model_precision_auto_conversion(backend):
    model64 = make_tree(seed=7, floating=False, mimic=False, count=5)
    model32 = model64.to_float32()

    q32, v32, a32, _ = _sample_inputs(model64, (4,), jnp.float32, seed=50)
    q64, v64, a64, _ = _sample_inputs(model64, (4,), jnp.float64, seed=50)

    # Model64 with float32 arrays
    out_32 = np.asarray(
        jax.jit(lambda q, v, a: aj.rnea(model64, q, v, a))(
            _wrap_q(model64, _to_device(q32, backend, jnp.float32)),
            _to_device(v32, backend, jnp.float32),
            _to_device(a32, backend, jnp.float32),
        )
    )
    # Model32 with float64 arrays
    out_64 = np.asarray(
        jax.jit(lambda q, v, a: aj.rnea(model32, q, v, a))(
            _wrap_q(model32, _to_device(q64, backend, jnp.float64)),
            _to_device(v64, backend, jnp.float64),
            _to_device(a64, backend, jnp.float64),
        )
    )
    np.testing.assert_allclose(out_32, _ref_rnea(model32, q32, v32, a32), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out_64, _ref_rnea(model32.to_float64(), q64, v64, a64), rtol=1e-11, atol=1e-11)


def test_rnea_cpu_threads_and_concurrency():
    model = make_tree(seed=8, floating=True, mimic=True, count=6)
    q_np, v_np, a_np, _ = _sample_inputs(model, (16,), jnp.float64, seed=60)
    ref = _ref_rnea(model, q_np, v_np, a_np)

    q = _wrap_q(model, _to_device(q_np, "cpu", jnp.float64))
    v = _to_device(v_np, "cpu", jnp.float64)
    a = _to_device(a_np, "cpu", jnp.float64)

    fn_mt = jax.jit(lambda q_, v_, a_: aj.rnea(model, q_, v_, a_, threads=4))
    np.testing.assert_allclose(np.asarray(fn_mt(q, v, a)), ref, rtol=1e-11, atol=1e-11)

    fn_st = jax.jit(lambda q_, v_, a_: aj.rnea(model, q_, v_, a_, threads=1))
    # Warm compile once, then hammer concurrently from 8 threads
    _ = np.asarray(fn_st(q, v, a))

    def worker(_):
        return np.asarray(fn_st(q, v, a))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(32)))
    for res in results:
        np.testing.assert_allclose(res, ref, rtol=1e-11, atol=1e-11)


def test_clear_traced_objects_cache():
    model = make_tree(seed=9, floating=False, mimic=False, count=4)
    q_np, v_np, a_np, _ = _sample_inputs(model, (2,), jnp.float64, seed=70)
    q = _wrap_q(model, _to_device(q_np, "cpu", jnp.float64))
    v = _to_device(v_np, "cpu", jnp.float64)
    a = _to_device(a_np, "cpu", jnp.float64)
    ref = _ref_rnea(model, q_np, v_np, a_np)

    fn = jax.jit(lambda q_, v_, a_: aj.rnea(model, q_, v_, a_))
    np.testing.assert_allclose(np.asarray(fn(q, v, a)), ref, rtol=1e-11, atol=1e-11)

    jax.clear_caches()
    cleared = aj.clear_traced_objects_cache()
    assert cleared >= 1

    # Re-tracing after clear works cleanly
    fn2 = jax.jit(lambda q_, v_, a_: aj.rnea(model, q_, v_, a_))
    np.testing.assert_allclose(np.asarray(fn2(q, v, a)), ref, rtol=1e-11, atol=1e-11)
