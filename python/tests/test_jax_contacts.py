"""Phase 3 tests: Contacts, constrained dynamics, impulse dynamics, constrained_step
(CPU + CUDA, float32 + float64, RECURSIVE + DIRECT, primal parity, AD, scan BPTT)."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import articulus as arti
import articulus.batch as ab
import articulus.jax as aj

from conftest import make_tree
from test_constrained_dynamics import chain as _make_chain, references as _scalar_refs

ASSETS = pathlib.Path(__file__).resolve().parents[2] / "assets" / "urdf"
_CACHE: dict[str, tuple] = {}


@pytest.fixture(scope="module", autouse=True)
def _cleanup_module_cache():
    yield
    _CACHE.clear()
    aj.clear_traced_objects_cache()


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


def _put(arr, platform: str, dtype):
    return jax.device_put(jnp.asarray(arr, dtype=dtype), jax.devices(platform)[0])


def _wrap_q(model, q_dev):
    if aj._ffi.get_model_ref(model).layout.requires_configuration:
        return aj.Configuration.from_q(model, q_dev)
    return q_dev


def _get_model_and_contacts(name: str):
    if name in _CACHE:
        return _CACHE[name]
    if name == "chain_6":
        model, contacts = _make_chain()
    elif name == "tree_floating_mimic":
        model = make_tree(seed=12, floating=True, mimic=True, count=5)
        contacts = arti.ContactSet(
            model,
            [(model.num_frames - 1, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)],
        )
    elif name == "go2":
        model = arti.load_urdf(str(ASSETS / "go2/go2.urdf"), free_floating_base=True)
        contacts = arti.ContactSet(
            model,
            [
                ("FL_foot", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED),
                ("FR_foot", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL),
            ],
        )
    else:
        raise ValueError(name)
    _CACHE[name] = (model, contacts)
    return model, contacts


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


def _sample_q(model, B: int, seed: int):
    return np.stack([arti.random_configuration(model, seed=seed + i) for i in range(B)])


@pytest.mark.parametrize("platform", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("solver", [arti.ConstraintSolver.RECURSIVE, arti.ConstraintSolver.DIRECT])
@pytest.mark.parametrize("model_name", ["chain_6", "tree_floating_mimic", "go2"])
def test_contacts_and_constrained_dynamics_parity(model_name, solver, dtype, platform):
    model, contacts = _get_model_and_contacts(model_name)
    B = 4
    rng = np.random.default_rng(701)
    q_np64 = _sample_q(model, B, seed=701)
    v_np64 = rng.standard_normal((B, model.nv)) * 0.3
    a_np64 = rng.standard_normal((B, model.nv)) * 0.3
    tau_np64 = rng.standard_normal((B, model.nv)) * 0.5
    f_np64 = rng.standard_normal((B, contacts.force_dimension)) * 0.4
    ext_np64 = rng.standard_normal((B, model.num_bodies, 6)) * 0.2
    dt = 0.005
    restitution = 0.25

    solver_tol = 1e-5 if dtype == np.float32 else 1e-12
    solver_mu = 1e-2 if (dtype == np.float32 and solver == arti.ConstraintSolver.RECURSIVE) else None
    settings = arti.ConstraintSettings(
        solver=solver, mu=solver_mu, max_iterations=200, Kp=10.0, Kd=2.0, tolerance=solver_tol
    )
    # Build valid reference poses (B, n_contacts * 7): (qw, qx, qy, qz, px, py, pz)
    refs_np64 = np.stack([_scalar_refs(model, contacts, q_np64[i], 900 + i) for i in range(B)])

    if dtype == np.float32:
        m32 = model.to_float32()
        ws = ab.BatchWorkspace32(m32, B, threads=1)
        contacts_ref = arti.ContactSet32(m32, contacts.contacts)
    else:
        ws = ab.BatchWorkspace(model, B, threads=1)
        contacts_ref = contacts
    q_np = q_np64.astype(dtype)
    v_np = v_np64.astype(dtype)
    a_np = a_np64.astype(dtype)
    tau_np = tau_np64.astype(dtype)
    f_np = f_np64.astype(dtype)
    ext_np = ext_np64.astype(dtype)
    refs_np = refs_np64.astype(dtype)

    tol = 1e-2 if dtype == np.float32 else 1e-8
    q_j = _wrap_q(model, _put(q_np, platform, dtype))
    v_j = _put(v_np, platform, dtype)
    a_j = _put(a_np, platform, dtype)
    tau_j = _put(tau_np, platform, dtype)
    f_j = _put(f_np, platform, dtype)
    ext_j = _put(ext_np, platform, dtype)
    refs_j = _put(refs_np, platform, dtype)

    # 1. contact_acceleration & contact_jacobian_transpose_matvec
    ca_ref = ab.contact_acceleration(ws, contacts_ref, q_np, v_np, a_np)
    ca_j = jax.jit(lambda q, v, a: aj.contact_acceleration(model, contacts, q, v, a))(q_j, v_j, a_j)
    np.testing.assert_allclose(np.asarray(ca_j), ca_ref, rtol=tol, atol=tol)

    jt_ref = ab.contact_jacobian_transpose_matvec(ws, contacts_ref, q_np, f_np)
    jt_j = jax.jit(lambda q, f: aj.contact_jacobian_transpose_matvec(model, contacts, q, f))(q_j, f_j)
    np.testing.assert_allclose(np.asarray(jt_j), jt_ref, rtol=tol, atol=tol)

    # 2. rnea, aba, step, nonlinear_effects with contacts + contact_forces
    rnea_ref = ab.rnea(ws, q_np, v_np, a_np, contacts=contacts_ref, contact_forces=f_np, external_forces=ext_np)
    rnea_j = jax.jit(
        lambda q, v, a, f, e: aj.rnea(model, q, v, a, contacts=contacts, contact_forces=f, external_forces=e)
    )(q_j, v_j, a_j, f_j, ext_j)
    np.testing.assert_allclose(np.asarray(rnea_j), rnea_ref, rtol=tol, atol=tol)

    aba_ref = ab.aba(ws, q_np, v_np, tau_np, contacts=contacts_ref, contact_forces=f_np, external_forces=ext_np)
    aba_j = jax.jit(
        lambda q, v, t, f, e: aj.aba(model, q, v, t, contacts=contacts, contact_forces=f, external_forces=e)
    )(q_j, v_j, tau_j, f_j, ext_j)
    np.testing.assert_allclose(np.asarray(aba_j), aba_ref, rtol=tol, atol=tol)

    nl_ref = ab.nonlinear_effects(ws, q_np, v_np, contacts=contacts_ref, contact_forces=f_np)
    nl_j = jax.jit(
        lambda q, v, f: aj.nonlinear_effects(model, q, v, contacts=contacts, contact_forces=f)
    )(q_j, v_j, f_j)
    np.testing.assert_allclose(np.asarray(nl_j), nl_ref, rtol=tol, atol=tol)

    qn_s_ref, vn_s_ref = ab.step(ws, q_np, v_np, tau_np, dt, contacts=contacts_ref, contact_forces=f_np)
    qn_s_j, vn_s_j = jax.jit(
        lambda q, v, t, f: aj.step(model, q, v, t, dt, contacts=contacts, contact_forces=f)
    )(q_j, v_j, tau_j, f_j)
    qn_s_val = qn_s_j.assemble()[0] if isinstance(qn_s_j, aj.Configuration) else qn_s_j
    np.testing.assert_allclose(np.asarray(qn_s_val), qn_s_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(vn_s_j), vn_s_ref, rtol=tol, atol=tol)

    # 3. constrained_aba (with references, external_forces, and lambda_guess)
    ca_a_ref, ca_lam_ref, _ = ab.constrained_aba(
        ws, contacts_ref, q_np, v_np, tau_np, settings=settings, references=refs_np, external_forces=ext_np
    )
    ca_a_j, ca_lam_j = jax.jit(
        lambda q, v, t, r, e: aj.constrained_aba(
            model, contacts, q, v, t, settings=settings, references=r, external_forces=e
        )
    )(q_j, v_j, tau_j, refs_j, ext_j)
    np.testing.assert_allclose(np.asarray(ca_a_j), ca_a_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(ca_lam_j), ca_lam_ref, rtol=tol, atol=tol)

    # Warm-started constrained_aba
    ca_a_w, ca_lam_w = jax.jit(
        lambda q, v, t, r, g, e: aj.constrained_aba(
            model, contacts, q, v, t, settings=settings, references=r, lambda_guess=g, external_forces=e
        )
    )(q_j, v_j, tau_j, refs_j, ca_lam_j, ext_j)
    np.testing.assert_allclose(np.asarray(ca_a_w), ca_a_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(ca_lam_w), ca_lam_ref, rtol=tol, atol=tol)

    # 4. impulse_dynamics
    vp_ref, imp_ref, _ = ab.impulse_dynamics(ws, contacts_ref, q_np, v_np, restitution=restitution, settings=settings)
    vp_j, imp_j = jax.jit(
        lambda q, v: aj.impulse_dynamics(model, contacts, q, v, restitution=restitution, settings=settings)
    )(q_j, v_j)
    np.testing.assert_allclose(np.asarray(vp_j), vp_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(imp_j), imp_ref, rtol=tol, atol=tol)

    # 5. constrained_step (with applied forces + external_forces + references)
    qn_ref, vn_ref, lam_ref, _ = ab.constrained_step(
        ws, contacts_ref, q_np, v_np, tau_np, dt,
        settings=settings, references=refs_np, external_forces=ext_np,
        applied=contacts_ref, applied_forces=f_np,
    )
    qn_j, vn_j, lam_j = jax.jit(
        lambda q, v, t, r, e, f: aj.constrained_step(
            model, contacts, q, v, t, dt,
            settings=settings, references=r, external_forces=e,
            applied=contacts, applied_forces=f,
        )
    )(q_j, v_j, tau_j, refs_j, ext_j, f_j)
    qn_val = qn_j.assemble()[0] if isinstance(qn_j, aj.Configuration) else qn_j
    np.testing.assert_allclose(np.asarray(qn_val), qn_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(vn_j), vn_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(lam_j), lam_ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("platform", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("solver", [arti.ConstraintSolver.RECURSIVE, arti.ConstraintSolver.DIRECT])
@pytest.mark.parametrize("model_name", ["chain_6", "tree_floating_mimic"])
def test_contacts_ad_jacfwd_jacrev_and_fd(model_name, solver, dtype, platform):
    model, contacts = _get_model_and_contacts(model_name)
    B = 2
    rng = np.random.default_rng(702)
    q0_np = _sample_q(model, B, seed=702)
    v0 = _put(rng.standard_normal((B, model.nv)) * 0.25, platform, dtype)
    a0 = _put(rng.standard_normal((B, model.nv)) * 0.25, platform, dtype)
    tau0 = _put(rng.standard_normal((B, model.nv)) * 0.3, platform, dtype)
    f0 = _put(rng.standard_normal((B, contacts.force_dimension)) * 0.3, platform, dtype)
    ext0 = _put(rng.standard_normal((B, model.num_bodies, 6)) * 0.15, platform, dtype)
    dq0 = _put(np.zeros((B, model.nv)), platform, dtype)

    refs_np = np.stack([_scalar_refs(model, contacts, q0_np[i], 950 + i) for i in range(B)])
    refs0 = _put(refs_np, platform, dtype)
    # Match test_torch_constrained.py: mu=1e-2 avoids eps/mu roundoff in RECURSIVE solve & FD.
    settings = arti.ConstraintSettings(
        solver=solver,
        mu=1e-2 if solver == arti.ConstraintSolver.RECURSIVE else None,
        max_iterations=200,
        Kp=5.0,
        Kd=1.0,
    )
    dt = 0.004

    w_nv = _put(rng.standard_normal((B, model.nv)), platform, dtype)
    w_m = _put(rng.standard_normal((B, contacts.force_dimension)), platform, dtype)
    w_nv2 = _put(rng.standard_normal((B, model.nv)), platform, dtype)

    make_q = lambda dq: _make_config_from_tangent(model, q0_np, dq)

    def _cstep_loss(dq, v, tau, f, ext):
        qn, vn, lam = aj.constrained_step(
            model, contacts, make_q(dq), v, tau, dt,
            settings=settings, references=refs0, external_forces=ext,
            applied=contacts, applied_forces=f,
        )
        diff = aj.difference(model, _wrap_q(model, _put(q0_np, platform, dtype)), qn)
        return jnp.sum(diff * w_nv) + jnp.sum(vn * w_nv2) + jnp.sum(lam * w_m)

    cases = [
        (
            "contact_acceleration",
            lambda dq, v, a: jnp.sum(aj.contact_acceleration(model, contacts, make_q(dq), v, a) * w_m),
            (dq0, v0, a0),
        ),
        (
            "contact_jt_mv",
            lambda dq, f: jnp.sum(aj.contact_jacobian_transpose_matvec(model, contacts, make_q(dq), f) * w_nv),
            (dq0, f0),
        ),
        (
            "constrained_aba",
            lambda dq, v, tau, ext: (
                lambda res: jnp.sum(res[0] * w_nv) + jnp.sum(res[1] * w_m)
            )(aj.constrained_aba(model, contacts, make_q(dq), v, tau, settings=settings, references=refs0, external_forces=ext)),
            (dq0, v0, tau0, ext0),
        ),
        (
            "impulse_dynamics",
            lambda dq, v: (
                lambda res: jnp.sum(res[0] * w_nv) + jnp.sum(res[1] * w_m)
            )(aj.impulse_dynamics(model, contacts, make_q(dq), v, restitution=0.2, settings=settings)),
            (dq0, v0),
        ),
        ("constrained_step", _cstep_loss, (dq0, v0, tau0, f0, ext0)),
        (
            "aba_with_contacts",
            lambda dq, v, tau, f: jnp.sum(
                aj.aba(model, make_q(dq), v, tau, contacts=contacts, contact_forces=f) * w_nv
            ),
            (dq0, v0, tau0, f0),
        ),
    ]

    tol_ad = 3e-3 if dtype == np.float32 else 1e-7
    for name, fn, args in cases:
        argnums = tuple(range(len(args)))
        g_fwd = jax.jit(jax.jacfwd(fn, argnums=argnums))(*args)
        g_rev = jax.jit(jax.jacrev(fn, argnums=argnums))(*args)
        for i, (gf, gr) in enumerate(zip(g_fwd, g_rev)):
            np.testing.assert_allclose(
                np.asarray(gf), np.asarray(gr), rtol=tol_ad, atol=tol_ad,
                err_msg=f"{name} arg {i} jacfwd != jacrev ({model_name}, {solver}, {dtype}, {platform})",
            )
        if dtype == np.float64:
            eps = 1e-5
            for i in range(len(args)):
                flat_len = args[i].size
                for k in range(min(flat_len, 4)):
                    e = np.zeros(flat_len, dtype=np.float64)
                    e[k] = eps
                    e_j = _put(e.reshape(args[i].shape), platform, np.float64)
                    ap = list(args)
                    am = list(args)
                    ap[i] = args[i] + e_j
                    am[i] = args[i] - e_j
                    fd = float((fn(*ap) - fn(*am)) / (2.0 * eps))
                    an = float(np.asarray(g_rev[i]).reshape(-1)[k])
                    np.testing.assert_allclose(
                        an, fd, rtol=1e-4, atol=1e-5,
                        err_msg=f"{name} arg {i}[{k}] AD != FD ({model_name}, {solver}, {platform})",
                    )


@pytest.mark.parametrize("platform", _DEVICES)
def test_constrained_step_lax_scan_bptt(platform):
    """Verify multi-step constrained_step rollout + BPTT grad through jax.lax.scan."""
    model, contacts = _get_model_and_contacts("tree_floating_mimic")
    B, T = 4, 8
    rng = np.random.default_rng(703)
    q0_np = _sample_q(model, B, seed=703)
    q0 = _wrap_q(model, _put(q0_np, platform, np.float64))
    v0 = _put(rng.standard_normal((B, model.nv)) * 0.1, platform, np.float64)
    u_seq = _put(rng.standard_normal((T, B, model.nv)) * 0.2, platform, np.float64)
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.RECURSIVE, Kd=1.0)
    dt = 0.002

    def rollout_loss(u_tr):
        def body(carry, u_t):
            q, v, lam_prev = carry
            qn, vn, lam = aj.constrained_step(
                model, contacts, q, v, u_t, dt, settings=settings, lambda_guess=lam_prev
            )
            step_cost = jnp.sum(vn ** 2) + 0.01 * jnp.sum(lam ** 2)
            return (qn, vn, lam), step_cost

        lam0 = jnp.zeros((B, contacts.force_dimension), dtype=jnp.float64)
        _, costs = jax.lax.scan(body, (q0, v0, lam0), u_tr)
        return jnp.sum(costs)

    g_rev = jax.jit(jax.grad(rollout_loss))(u_seq)
    # Check against finite differences along a random direction
    d_u = _put(rng.standard_normal(u_seq.shape), platform, np.float64)
    eps = 1e-6
    fd_dir = float((rollout_loss(u_seq + eps * d_u) - rollout_loss(u_seq - eps * d_u)) / (2.0 * eps))
    an_dir = float(jnp.sum(g_rev * d_u))
    np.testing.assert_allclose(an_dir, fd_dir, rtol=1e-4, atol=1e-5)
