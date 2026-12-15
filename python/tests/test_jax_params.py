"""Phase 3 tests: Functional per-robot parameter overrides, analytical parameter JVPs/VJPs,
vmap domain randomization (`sim_dr`), parameter-learning BPTT, dense regressors, and Log-Cholesky."""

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

ASSETS = pathlib.Path(__file__).resolve().parents[2] / "assets" / "urdf"
_MODEL_CACHE: dict[str, tuple] = {}


@pytest.fixture(scope="module", autouse=True)
def _cleanup_module_cache():
    yield
    _MODEL_CACHE.clear()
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


def _make_model(name: str):
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name][0]
    if name == "tree_fixed":
        m = make_tree(seed=21, floating=False, mimic=False, count=5)
    elif name == "tree_floating_mimic":
        m = make_tree(seed=22, floating=True, mimic=True, count=5)
    else:
        raise ValueError(name)
    nv = m.nv
    m = (
        m.with_armature(np.full(nv, 0.05))
        .with_damping(np.full(nv, 0.1))
        .with_friction(np.full(nv, 0.08), np.full(nv, 0.2))
    )
    c = arti.ContactSet(
        m, [(m.num_frames - 1, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)]
    )
    _MODEL_CACHE[name] = (m, c)
    return m


def _make_contacts(name: str):
    _make_model(name)
    return _MODEL_CACHE[name][1]


def _sample_q(model, B: int, seed: int):
    return np.stack([arti.random_configuration(model, seed=seed + i) for i in range(B)])


def _sample_physical_params(model, B: int, seed: int):
    rng = np.random.default_rng(seed)
    nb, nv = model.num_bodies, model.nv
    mass = np.zeros((B, nb))
    com = np.zeros((B, nb, 3))
    ic33 = np.zeros((B, nb, 3, 3))
    ic6 = np.zeros((B, nb, 6))
    for i in range(nb):
        inert = model.inertia(i)
        m0 = max(float(inert.mass), 0.3)
        c0 = np.asarray(inert.com, dtype=np.float64)
        I0 = np.asarray(inert.inertia_com, dtype=np.float64)
        for r in range(B):
            scale = rng.uniform(0.7, 1.4)
            mass[r, i] = m0 * scale
            com[r, i] = c0 + rng.uniform(-0.03, 0.03, size=3)
            I = I0 * scale + np.eye(3) * 0.02
            ic33[r, i] = I
            ic6[r, i] = [I[0, 0], I[0, 1], I[0, 2], I[1, 1], I[1, 2], I[2, 2]]
    grav = np.tile(np.array([0.0, 0.0, -9.81]), (B, 1)) + rng.uniform(-0.5, 0.5, size=(B, 3))
    arm = rng.uniform(0.01, 0.2, size=(B, nv))
    damp = rng.uniform(0.01, 0.3, size=(B, nv))
    fric = rng.uniform(0.01, 0.2, size=(B, nv))
    fvel = rng.uniform(0.1, 0.5, size=(B, nv))
    # Nominal placements perturbed slightly
    # Extract nominal Xtree poses from SE3(R, t)
    # Use small twist perturbation around identity/nominal via SE3.exp
    xi = rng.uniform(-0.08, 0.08, size=(B, nb, 6))
    trans = rng.uniform(-0.1, 0.1, size=(B, nb, 3))
    return dict(
        mass=mass, com=com, ic33=ic33, ic6=ic6,
        grav=grav, arm=arm, damp=damp, fric=fric, fvel=fvel,
        xi=xi, trans=trans,
    )


@pytest.mark.parametrize("platform", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("model_name", ["tree_fixed", "tree_floating_mimic"])
def test_functional_param_overrides_parity(model_name, dtype, platform):
    model = _make_model(model_name)
    contacts = _make_contacts(model_name)
    B = 4
    rng = np.random.default_rng(801)
    q_np = _sample_q(model, B, seed=801)
    v_np = rng.standard_normal((B, model.nv)) * 0.3
    a_np = rng.standard_normal((B, model.nv)) * 0.3
    tau_np = rng.standard_normal((B, model.nv)) * 0.4
    ext_np = rng.standard_normal((B, model.num_bodies, 6)) * 0.2
    f_np = rng.standard_normal((B, contacts.force_dimension)) * 0.3
    dt = 0.005
    p = _sample_physical_params(model, B, seed=802)

    # Upload identical overrides into CPU BatchWorkspace reference
    ws = ab.BatchWorkspace(model, B, threads=1)
    ws.upload_inertias(p["mass"], p["com"], p["ic33"])
    ws.upload_translations(p["trans"])
    ws.upload_gravity(p["grav"])
    ws.upload_armature(p["arm"])
    ws.upload_damping(p["damp"])
    ws.upload_friction(p["fric"], p["fvel"])

    tol = 3e-3 if dtype == np.float32 else 1e-8
    q_j = _wrap_q(model, _put(q_np, platform, dtype))
    v_j = _put(v_np, platform, dtype)
    a_j = _put(a_np, platform, dtype)
    tau_j = _put(tau_np, platform, dtype)
    ext_j = _put(ext_np, platform, dtype)
    f_j = _put(f_np, platform, dtype)
    p_kw = dict(
        mass=_put(p["mass"], platform, dtype),
        com=_put(p["com"], platform, dtype),
        inertia_com=_put(p["ic33"], platform, dtype),
        placements=_put(p["trans"], platform, dtype),
        gravity=_put(p["grav"], platform, dtype),
        armature=_put(p["arm"], platform, dtype),
        damping=_put(p["damp"], platform, dtype),
        friction=_put(p["fric"], platform, dtype),
        friction_velocity=_put(p["fvel"], platform, dtype),
    )

    # rnea, aba, step, nonlinear_effects, generalized_gravity
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda: aj.rnea(model, q_j, v_j, a_j, external_forces=ext_j, **p_kw))()),
        ab.rnea(ws, q_np, v_np, a_np, external_forces=ext_np),
        rtol=tol, atol=tol,
    )
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda: aj.aba(model, q_j, v_j, tau_j, external_forces=ext_j, **p_kw))()),
        ab.aba(ws, q_np, v_np, tau_np, external_forces=ext_np),
        rtol=tol, atol=tol,
    )
    qn_j, vn_j = jax.jit(lambda: aj.step(model, q_j, v_j, tau_j, dt, external_forces=ext_j, **p_kw))()
    qn_ref, vn_ref = ab.step(ws, q_np, v_np, tau_np, dt, external_forces=ext_np)
    qn_val = qn_j.assemble()[0] if isinstance(qn_j, aj.Configuration) else qn_j
    np.testing.assert_allclose(np.asarray(qn_val), qn_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(vn_j), vn_ref, rtol=tol, atol=tol)

    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda: aj.nonlinear_effects(model, q_j, v_j, **p_kw))()),
        ab.nonlinear_effects(ws, q_np, v_np),
        rtol=tol, atol=tol,
    )
    g_kw = {k: p_kw[k] for k in ("mass", "com", "inertia_com", "placements", "gravity")}
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda: aj.generalized_gravity(model, q_j, **g_kw))()),
        ab.generalized_gravity(ws, q_np),
        rtol=tol, atol=tol,
    )

    # constrained_aba, impulse_dynamics, constrained_step, contact_jt_mv
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.RECURSIVE)
    ca_a_j, ca_l_j = jax.jit(
        lambda: aj.constrained_aba(model, contacts, q_j, v_j, tau_j, settings=settings, external_forces=ext_j, **p_kw)
    )()
    ca_a_ref, ca_l_ref, _ = ab.constrained_aba(
        ws, contacts, q_np, v_np, tau_np, settings=settings, external_forces=ext_np
    )
    np.testing.assert_allclose(np.asarray(ca_a_j), ca_a_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(ca_l_j), ca_l_ref, rtol=tol, atol=tol)

    vp_j, imp_j = jax.jit(
        lambda: aj.impulse_dynamics(model, contacts, q_j, v_j, restitution=0.1, settings=settings, **p_kw)
    )()
    vp_ref, imp_ref, _ = ab.impulse_dynamics(ws, contacts, q_np, v_np, restitution=0.1, settings=settings)
    np.testing.assert_allclose(np.asarray(vp_j), vp_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(imp_j), imp_ref, rtol=tol, atol=tol)

    cqn_j, cvn_j, clam_j = jax.jit(
        lambda: aj.constrained_step(model, contacts, q_j, v_j, tau_j, dt, settings=settings, external_forces=ext_j, **p_kw)
    )()
    cqn_ref, cvn_ref, clam_ref, _ = ab.constrained_step(
        ws, contacts, q_np, v_np, tau_np, dt, settings=settings, external_forces=ext_np
    )
    cqn_val = cqn_j.assemble()[0] if isinstance(cqn_j, aj.Configuration) else cqn_j
    np.testing.assert_allclose(np.asarray(cqn_val), cqn_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(cvn_j), cvn_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(clam_j), clam_ref, rtol=tol, atol=tol)

    jt_j = jax.jit(
        lambda: aj.contact_jacobian_transpose_matvec(model, contacts, q_j, f_j, placements=p_kw["placements"])
    )()
    jt_ref = ab.contact_jacobian_transpose_matvec(ws, contacts, q_np, f_np)
    np.testing.assert_allclose(np.asarray(jt_j), jt_ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("platform", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_parameter_ad_all_10_parameters_and_ops(dtype, platform):
    """Verify jacfwd == jacrev == FD w.r.t. all 10 parameter kinds (physical, barycentric,
    SE3 placements, translations, gravity, armature, damping, friction) + external_forces."""
    model = _make_model("tree_floating_mimic")
    contacts = _make_contacts("tree_floating_mimic")
    B = 2
    rng = np.random.default_rng(803)
    q_np = _sample_q(model, B, seed=803)
    q_j = _wrap_q(model, _put(q_np, platform, dtype))
    v_j = _put(rng.standard_normal((B, model.nv)) * 0.25, platform, dtype)
    a_j = _put(rng.standard_normal((B, model.nv)) * 0.25, platform, dtype)
    tau_j = _put(rng.standard_normal((B, model.nv)) * 0.3, platform, dtype)
    ext_j = _put(rng.standard_normal((B, model.num_bodies, 6)) * 0.15, platform, dtype)
    f_j = _put(rng.standard_normal((B, contacts.force_dimension)) * 0.2, platform, dtype)
    p = _sample_physical_params(model, B, seed=804)

    mass_j = _put(p["mass"], platform, dtype)
    com_j = _put(p["com"], platform, dtype)
    ic6_j = _put(p["ic6"], platform, dtype)
    theta_j = _put(rng.standard_normal((B, model.num_bodies, 10)) * 0.2, platform, dtype)
    pi_j = aj.log_cholesky_to_inertial_params(theta_j)
    xi_j = _put(p["xi"], platform, dtype)
    trans_j = _put(p["trans"], platform, dtype)
    grav_j = _put(p["grav"], platform, dtype)
    arm_j = _put(p["arm"], platform, dtype)
    damp_j = _put(p["damp"], platform, dtype)
    fric_j = _put(p["fric"], platform, dtype)
    fvel_j = _put(p["fvel"], platform, dtype)

    w_nv = _put(rng.standard_normal((B, model.nv)), platform, dtype)
    w_nv2 = _put(rng.standard_normal((B, model.nv)), platform, dtype)
    w_m = _put(rng.standard_normal((B, contacts.force_dimension)), platform, dtype)
    dt = 0.004
    # Match test_torch_constrained.py: mu=1e-2 keeps RECURSIVE eps/mu roundoff below FD tolerance.
    settings = arti.ConstraintSettings(
        solver=arti.ConstraintSolver.RECURSIVE, mu=1e-2, max_iterations=200
    )

    # Group A: physical inertias + SE3 placements + gravity + joint dynamics + external_forces
    def _loss_rnea_phys(m, c, ic, xi, g, arm, damp, fric, ext):
        pl = aj.SE3.exp(xi)
        return jnp.sum(
            aj.rnea(
                model, q_j, v_j, a_j, external_forces=ext,
                mass=m, com=c, inertia_com=ic, placements=pl, gravity=g,
                armature=arm, damping=damp, friction=fric, friction_velocity=fvel_j,
            ) * w_nv
        )

    def _loss_aba_bary(pi, tr, g, arm, damp, fric, ext):
        return jnp.sum(
            aj.aba(
                model, q_j, v_j, tau_j, external_forces=ext,
                inertias=pi, placements=tr, gravity=g,
                armature=arm, damping=damp, friction=fric, friction_velocity=fvel_j,
            ) * w_nv
        )

    def _loss_step_bary(pi, xi, g, damp):
        qn, vn = aj.step(
            model, q_j, v_j, tau_j, dt,
            inertial_params=pi, placements=aj.SE3.exp(xi), gravity=g, damping=damp,
        )
        diff = aj.difference(model, q_j, qn)
        return jnp.sum(diff * w_nv) + jnp.sum(vn * w_nv2)

    def _loss_caba_phys(m, c, ic, xi, g, arm, ext):
        a, lam = aj.constrained_aba(
            model, contacts, q_j, v_j, tau_j, settings=settings, external_forces=ext,
            mass=m, com=c, inertia_com=ic, placements=aj.SE3.exp(xi), gravity=g, armature=arm,
        )
        return jnp.sum(a * w_nv) + jnp.sum(lam * w_m)

    def _loss_imp_bary(pi, tr, arm):
        vp, imp = aj.impulse_dynamics(
            model, contacts, q_j, v_j, restitution=0.15, settings=settings,
            inertial_params=pi, placements=tr, armature=arm,
        )
        return jnp.sum(vp * w_nv) + jnp.sum(imp * w_m)

    def _loss_cstep_bary(pi, xi, g, damp, ext):
        qn, vn, lam = aj.constrained_step(
            model, contacts, q_j, v_j, tau_j, dt, settings=settings, external_forces=ext,
            inertial_params=pi, placements=aj.SE3.exp(xi), gravity=g, damping=damp,
        )
        diff = aj.difference(model, q_j, qn)
        return jnp.sum(diff * w_nv) + jnp.sum(vn * w_nv2) + jnp.sum(lam * w_m)

    def _loss_cjt_se3(xi, f):
        return jnp.sum(
            aj.contact_jacobian_transpose_matvec(model, contacts, q_j, f, placements=aj.SE3.exp(xi)) * w_nv
        )

    cases = [
        ("rnea_phys", _loss_rnea_phys, (mass_j, com_j, ic6_j, xi_j, grav_j, arm_j, damp_j, fric_j, ext_j)),
        ("aba_bary", _loss_aba_bary, (pi_j, trans_j, grav_j, arm_j, damp_j, fric_j, ext_j)),
        ("step_bary", _loss_step_bary, (pi_j, xi_j, grav_j, damp_j)),
        ("caba_phys", _loss_caba_phys, (mass_j, com_j, ic6_j, xi_j, grav_j, arm_j, ext_j)),
        ("imp_bary", _loss_imp_bary, (pi_j, trans_j, arm_j)),
        ("cstep_bary", _loss_cstep_bary, (pi_j, xi_j, grav_j, damp_j, ext_j)),
        ("cjt_se3", _loss_cjt_se3, (xi_j, f_j)),
    ]

    tol_ad = 3e-3 if dtype == np.float32 else 1e-7
    for name, fn, args in cases:
        argnums = tuple(range(len(args)))
        g_fwd = jax.jit(jax.jacfwd(fn, argnums=argnums))(*args)
        g_rev = jax.jit(jax.jacrev(fn, argnums=argnums))(*args)
        for i, (gf, gr) in enumerate(zip(g_fwd, g_rev)):
            np.testing.assert_allclose(
                np.asarray(gf), np.asarray(gr), rtol=tol_ad, atol=tol_ad,
                err_msg=f"{name} arg {i} jacfwd != jacrev ({dtype}, {platform})",
            )
        if dtype == np.float64:
            eps = 1e-5
            for i in range(len(args)):
                d_dir = _put(rng.standard_normal(args[i].shape), platform, np.float64)
                ap, am = list(args), list(args)
                ap[i] = args[i] + eps * d_dir
                am[i] = args[i] - eps * d_dir
                fd = float((fn(*ap) - fn(*am)) / (2.0 * eps))
                an = float(jnp.sum(g_rev[i] * d_dir))
                np.testing.assert_allclose(
                    an, fd, rtol=1e-4, atol=1e-5,
                    err_msg=f"{name} arg {i} AD != FD ({platform})",
                )


@pytest.mark.parametrize("platform", _DEVICES)
def test_vmap_domain_randomization_sim_dr_and_param_bptt(platform):
    """Test jax.vmap over per-robot parameters (`sim_dr` pattern) + parameter-learning BPTT."""
    model = _make_model("tree_fixed")
    B, T = 8, 6
    rng = np.random.default_rng(805)
    q0 = _wrap_q(model, _put(_sample_q(model, B, seed=805), platform, np.float64))
    v0 = _put(rng.standard_normal((B, model.nv)) * 0.2, platform, np.float64)
    tau0 = _put(rng.standard_normal((B, model.nv)) * 0.3, platform, np.float64)
    p = _sample_physical_params(model, B, seed=806)
    mass_b = _put(p["mass"], platform, np.float64)
    grav_b = _put(p["grav"], platform, np.float64)
    dt = 0.005

    # 1. vmap(step) with per-robot (q, v, tau, mass, gravity) matches direct batched call
    qn_vmap, vn_vmap = jax.jit(
        jax.vmap(lambda q, v, t, m, g: aj.step(model, q, v, t, dt, mass=m, gravity=g))
    )(q0, v0, tau0, mass_b, grav_b)
    qn_bat, vn_bat = jax.jit(
        lambda q, v, t, m, g: aj.step(model, q, v, t, dt, mass=m, gravity=g)
    )(q0, v0, tau0, mass_b, grav_b)
    qn_vmap_val = qn_vmap.assemble()[0] if isinstance(qn_vmap, aj.Configuration) else qn_vmap
    qn_bat_val = qn_bat.assemble()[0] if isinstance(qn_bat, aj.Configuration) else qn_bat
    np.testing.assert_allclose(np.asarray(qn_vmap_val), np.asarray(qn_bat_val), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(vn_vmap), np.asarray(vn_bat), rtol=1e-12, atol=1e-12)

    # 2. vmap over ONLY mass with shared (q, v, tau) (in_axes=(None, None, None, 0))
    q0_single = jax.tree_util.tree_map(lambda x: x[0], q0)
    q0_bcast = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (B,) + x.shape), q0_single)
    a_vm = jax.jit(
        jax.vmap(lambda q, v, t, m: aj.aba(model, q, v, t, mass=m), in_axes=(None, None, None, 0))
    )(q0_single, v0[0], tau0[0], mass_b)
    a_direct = jax.jit(
        lambda q, v, t, m: aj.aba(model, q, v, t, mass=m)
    )(q0_bcast, jnp.broadcast_to(v0[0], (B, model.nv)), jnp.broadcast_to(tau0[0], (B, model.nv)), mass_b)
    np.testing.assert_allclose(np.asarray(a_vm), np.asarray(a_direct), rtol=1e-12, atol=1e-12)

    # 3. Parameter-learning BPTT through lax.scan w.r.t. Log-Cholesky theta, gravity, damping
    theta0 = _put(rng.standard_normal((model.num_bodies, 10)) * 0.2, platform, np.float64)
    g0 = _put(np.array([0.0, 0.0, -9.81]), platform, np.float64)
    damp0 = _put(np.full(model.nv, 0.1), platform, np.float64)
    u_seq = _put(rng.standard_normal((T, B, model.nv)) * 0.3, platform, np.float64)

    def bptt_loss(theta, grav, damp):
        pi = aj.log_cholesky_to_inertial_params(theta)

        def step_fn(carry, u_t):
            q, v = carry
            qn, vn = aj.step(model, q, v, u_t, dt, inertial_params=pi, gravity=grav, damping=damp)
            diff = aj.difference(model, q0, qn)
            return (qn, vn), jnp.sum(vn ** 2) + jnp.sum(diff ** 2)

        _, costs = jax.lax.scan(step_fn, (q0, v0), u_seq)
        return jnp.sum(costs)

    g_th, g_g, g_d = jax.jit(jax.grad(bptt_loss, argnums=(0, 1, 2)))(theta0, g0, damp0)
    eps = 1e-6
    for idx, (val, grad_an) in enumerate([(theta0, g_th), (g0, g_g), (damp0, g_d)]):
        d_dir = _put(rng.standard_normal(val.shape), platform, np.float64)
        args_p = [theta0, g0, damp0]
        args_m = [theta0, g0, damp0]
        args_p[idx] = val + eps * d_dir
        args_m[idx] = val - eps * d_dir
        fd = float((bptt_loss(*args_p) - bptt_loss(*args_m)) / (2.0 * eps))
        an = float(jnp.sum(grad_an * d_dir))
        np.testing.assert_allclose(an, fd, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("platform", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("model_name", ["tree_fixed", "tree_floating_mimic"])
def test_regressors_and_log_cholesky(model_name, dtype, platform):
    model = _make_model(model_name)
    B = 4
    rng = np.random.default_rng(807)
    ws = ab.BatchWorkspace(model, B, threads=1)
    q_np = _sample_q(model, B, seed=807)
    v_np = rng.standard_normal((B, model.nv)) * 0.4
    a_np = rng.standard_normal((B, model.nv)) * 0.4
    ext_np = rng.standard_normal((B, model.num_bodies, 6)) * 0.2

    tol = 3e-4 if dtype == np.float32 else 1e-10
    q_j = _wrap_q(model, _put(q_np, platform, dtype))
    v_j = _put(v_np, platform, dtype)
    a_j = _put(a_np, platform, dtype)
    ext_j = _put(ext_np, platform, dtype)

    # Single-output inertial regressor
    Y_ref = ab.joint_torque_regressor(ws, q_np, v_np, a_np)
    Y_j = jax.jit(lambda q, v, a: aj.joint_torque_regressor(model, q, v, a))(q_j, v_j, a_j)
    np.testing.assert_allclose(np.asarray(Y_j), Y_ref, rtol=tol, atol=tol)

    # Multi-output dict regressor + external_forces
    d_ref = ab.joint_torque_regressor(
        ws, q_np, v_np, a_np,
        placements=True, gravity=True, joint_dynamics=True, external_forces=ext_np,
    )
    d_j = jax.jit(
        lambda q, v, a, e: aj.joint_torque_regressor(
            model, q, v, a, placements=True, gravity=True, joint_dynamics=True, external_forces=e
        )
    )(q_j, v_j, a_j, ext_j)
    for k in ("inertial_params", "placements", "gravity", "armature", "damping", "friction"):
        np.testing.assert_allclose(np.asarray(d_j[k]), d_ref[k], rtol=tol, atol=tol)

    # Standalone gravity & joint_dynamics Jacobians
    G_ref = ab.rnea_gravity_jacobian(ws, q_np)
    G_j = jax.jit(lambda q: aj.rnea_gravity_jacobian(model, q))(q_j)
    np.testing.assert_allclose(np.asarray(G_j), G_ref, rtol=tol, atol=tol)

    da_ref, dd_ref, df_ref = ab.rnea_joint_dynamics_jacobian(ws, v_np, a_np)
    da_j, dd_j, df_j = jax.jit(lambda v, a: aj.rnea_joint_dynamics_jacobian(model, v, a))(v_j, a_j)
    np.testing.assert_allclose(np.asarray(da_j), da_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(dd_j), dd_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(df_j), df_ref, rtol=tol, atol=tol)

    # vmap over regressor
    G_vm = jax.jit(jax.vmap(lambda q: aj.rnea_gravity_jacobian(model, q)))(q_j)
    np.testing.assert_allclose(np.asarray(G_vm), G_ref, rtol=tol, atol=tol)

    # Log-Cholesky roundtrip & AD
    th = _put(rng.standard_normal((B, model.num_bodies, 10)) * 0.3, platform, dtype)
    pi = jax.jit(aj.log_cholesky_to_inertial_params)(th)
    th_back = jax.jit(aj.inertial_params_to_log_cholesky)(pi)
    np.testing.assert_allclose(np.asarray(th_back), np.asarray(th), rtol=tol, atol=tol)


@pytest.mark.parametrize("platform", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_pack_parameters_pytree_ad_vmap_and_scan(dtype, platform):
    """Test `pack_parameters` / `ModelParameters` PyTree across dynamics, contacts, AD, vmap, and scan."""
    model = _make_model("tree_floating_mimic")
    other_model = _make_model("tree_fixed")
    contacts = _make_contacts("tree_floating_mimic")
    B = 4
    rng = np.random.default_rng(811)
    q_j = _wrap_q(model, _put(_sample_q(model, B, seed=811), platform, dtype))
    v_j = _put(rng.standard_normal((B, model.nv)) * 0.25, platform, dtype)
    a_j = _put(rng.standard_normal((B, model.nv)) * 0.25, platform, dtype)
    tau_j = _put(rng.standard_normal((B, model.nv)) * 0.4, platform, dtype)
    f_j = _put(rng.standard_normal((B, contacts.force_dimension)) * 0.3, platform, dtype)
    p = _sample_physical_params(model, B, seed=812)
    mass_j = _put(p["mass"], platform, dtype)
    com_j = _put(p["com"], platform, dtype)
    ic33_j = _put(p["ic33"], platform, dtype)
    xi_j = _put(p["xi"], platform, dtype)
    grav_j = _put(p["grav"], platform, dtype)
    arm_j = _put(p["arm"], platform, dtype)
    damp_j = _put(p["damp"], platform, dtype)
    fric_j = _put(p["fric"], platform, dtype)
    fvel_j = _put(p["fvel"], platform, dtype)
    dt = 0.004
    settings = arti.ConstraintSettings(
        solver=arti.ConstraintSolver.RECURSIVE, mu=1e-2, max_iterations=200
    )

    # 1. Exact parity between `params=pack_parameters(...)` and inline kwargs across all ops
    def _eval_packed(q, v, a, tau, f, m, c, ic, xi, g, arm, damp, fric, fvel):
        pl = aj.SE3.exp(xi)
        params = aj.pack_parameters(
            model, mass=m, com=c, inertia_com=ic, placements=pl,
            gravity=g, armature=arm, damping=damp, friction=fric, friction_velocity=fvel,
        )
        t_rnea = aj.rnea(model, q, v, a, contacts=contacts, contact_forces=f, params=params)
        a_aba = aj.aba(model, q, v, tau, contacts=contacts, contact_forces=f, params=params)
        qn, vn = aj.step(model, q, v, tau, dt, params=params)
        h_nle = aj.nonlinear_effects(model, q, v, params=params)
        g_grav = aj.generalized_gravity(model, q, params=params)
        ca, clam = aj.constrained_aba(model, contacts, q, v, tau, settings=settings, params=params)
        vp, imp = aj.impulse_dynamics(model, contacts, q, v, restitution=0.1, settings=settings, params=params)
        cqn, cvn, c_lam = aj.constrained_step(
            model, contacts, q, v, tau, dt, settings=settings, params=params
        )
        jt = aj.contact_jacobian_transpose_matvec(model, contacts, q, f, params=params)
        return (t_rnea, a_aba, qn.assemble()[0], vn, h_nle, g_grav, ca, clam, vp, imp, cqn.assemble()[0], cvn, c_lam, jt)

    def _eval_inline(q, v, a, tau, f, m, c, ic, xi, g, arm, damp, fric, fvel):
        pl = aj.SE3.exp(xi)
        kw = dict(
            mass=m, com=c, inertia_com=ic, placements=pl,
            gravity=g, armature=arm, damping=damp, friction=fric, friction_velocity=fvel,
        )
        t_rnea = aj.rnea(model, q, v, a, contacts=contacts, contact_forces=f, **kw)
        a_aba = aj.aba(model, q, v, tau, contacts=contacts, contact_forces=f, **kw)
        qn, vn = aj.step(model, q, v, tau, dt, **kw)
        h_nle = aj.nonlinear_effects(model, q, v, **kw)
        g_grav = aj.generalized_gravity(model, q, mass=m, com=c, inertia_com=ic, placements=pl, gravity=g)
        ca, clam = aj.constrained_aba(model, contacts, q, v, tau, settings=settings, **kw)
        vp, imp = aj.impulse_dynamics(model, contacts, q, v, restitution=0.1, settings=settings, **kw)
        cqn, cvn, c_lam = aj.constrained_step(
            model, contacts, q, v, tau, dt, settings=settings, **kw
        )
        jt = aj.contact_jacobian_transpose_matvec(model, contacts, q, f, placements=pl)
        return (t_rnea, a_aba, qn.assemble()[0], vn, h_nle, g_grav, ca, clam, vp, imp, cqn.assemble()[0], cvn, c_lam, jt)

    args = (q_j, v_j, a_j, tau_j, f_j, mass_j, com_j, ic33_j, xi_j, grav_j, arm_j, damp_j, fric_j, fvel_j)
    out_packed = jax.jit(_eval_packed)(*args)
    out_inline = jax.jit(_eval_inline)(*args)
    tol = 1e-6 if dtype == np.float32 else 1e-13
    for i, (op, oi) in enumerate(zip(out_packed, out_inline)):
        np.testing.assert_allclose(np.asarray(op), np.asarray(oi), rtol=tol, atol=tol, err_msg=f"op {i}")

    # 2. vmap over ModelParameters PyTree + lax.scan with pre-packed params & BPTT AD
    u_seq = _put(rng.standard_normal((5, B, model.nv)) * 0.3, platform, dtype)

    def _scan_loss(m, c, ic, g, d):
        params = aj.pack_parameters(model, mass=m, com=c, inertia_com=ic, gravity=g, damping=d)

        def body(carry, u_t):
            qc, vc = carry
            qn, vn = aj.step(model, qc, vc, u_t, dt, params=params)
            return (qn, vn), jnp.sum(vn ** 2)

        (qf, vf), costs = jax.lax.scan(body, (q_j, v_j), u_seq)
        return jnp.sum(costs) + jnp.sum(aj.difference(model, q_j, qf) ** 2)

    g_fwd = jax.jit(jax.jacfwd(_scan_loss, argnums=(0, 1, 2, 3, 4)))(mass_j, com_j, ic33_j, grav_j, damp_j)
    g_rev = jax.jit(jax.jacrev(_scan_loss, argnums=(0, 1, 2, 3, 4)))(mass_j, com_j, ic33_j, grav_j, damp_j)
    tol_ad = 3e-3 if dtype == np.float32 else 1e-8
    for i, (gf, gr) in enumerate(zip(g_fwd, g_rev)):
        np.testing.assert_allclose(np.asarray(gf), np.asarray(gr), rtol=tol_ad, atol=tol_ad)

    # vmap over pre-packed ModelParameters
    params_bat = aj.pack_parameters(model, mass=mass_j, gravity=grav_j)
    qn_vm, vn_vm = jax.jit(
        jax.vmap(lambda q, v, t, pr: aj.step(model, q, v, t, dt, params=pr))
    )(q_j, v_j, tau_j, params_bat)
    qn_dir, vn_dir = jax.jit(
        lambda q, v, t, pr: aj.step(model, q, v, t, dt, params=pr)
    )(q_j, v_j, tau_j, params_bat)
    np.testing.assert_allclose(np.asarray(qn_vm.assemble()[0]), np.asarray(qn_dir.assemble()[0]), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(vn_vm), np.asarray(vn_dir), rtol=tol, atol=tol)

    # Error handling: conflicting kwargs or wrong model
    with pytest.raises(ValueError):
        aj.aba(model, q_j, v_j, tau_j, params=params_bat, mass=mass_j)
    with pytest.raises(ValueError):
        aj.aba(
            other_model,
            _wrap_q(other_model, _put(_sample_q(other_model, B, seed=813), platform, dtype)),
            _put(np.zeros((B, other_model.nv)), platform, dtype),
            _put(np.zeros((B, other_model.nv)), platform, dtype),
            params=params_bat,
        )
