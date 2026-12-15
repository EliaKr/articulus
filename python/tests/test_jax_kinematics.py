"""Phase 2 tests: kinematics, Jacobians, center of mass, configuration ops, and multi-tangent jacfwd."""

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
    if _is_manifold(model):
        return aj.Configuration.from_q(model, q_arr)
    return q_arr


def _make_model(name: str):
    if name == "tree_fixed_mimic":
        return make_tree(floating=False, mimic=True, seed=11)
    if name == "tree_floating_mimic":
        return make_tree(floating=True, mimic=True, seed=17)
    if name == "panda":
        return arti.load_urdf(str(ASSETS / "panda/panda.urdf"), constrain_mimic_joints=True)
    if name == "go2":
        return arti.load_urdf(str(ASSETS / "go2/go2.urdf"), free_floating_base=True)
    raise ValueError(name)


def _make_config_from_tangent(model, q0_np, dq):
    """Build a Configuration from base q0_np + right-trivialized tangent dq."""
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


def _sample_q(model, batch_size: int, seed: int):
    return np.stack([arti.random_configuration(model, seed=seed + i) for i in range(batch_size)])


def _sample_state(model, batch_size: int, seed: int):
    rng = np.random.default_rng(seed)
    ws = ab.BatchWorkspace(model, batch_size, threads=1)
    q = _sample_q(model, batch_size, seed=seed)
    v = rng.standard_normal((batch_size, model.nv)) * 0.4
    a = rng.standard_normal((batch_size, model.nv)) * 0.4
    return ws, q, v, a


@pytest.mark.parametrize("platform", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("model_name", ["tree_fixed_mimic", "tree_floating_mimic", "panda", "go2"])
@pytest.mark.parametrize(
    "reference",
    [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD],
)
def test_kinematics_jacobians_com_config_parity(model_name, reference, dtype, platform):
    model = _make_model(model_name)
    B = 4
    ws, q_np, v_np, a_np = _sample_state(model, B, seed=101)
    q2_np = _sample_q(model, B, seed=202)
    tol = 2e-4 if dtype == np.float32 else 1e-10

    q_j = _wrap_q(model, _put(q_np, platform, dtype))
    q2_j = _wrap_q(model, _put(q2_np, platform, dtype))
    v_j = _put(v_np, platform, dtype)
    a_j = _put(a_np, platform, dtype)

    # Pick single and multiple frames/bodies
    nf = model.num_frames
    nb = model.num_bodies
    f_single = nf - 1
    f_multi = sorted(set([0, nf // 2, nf - 1]))
    b_single = nb - 1
    b_multi = sorted(set([0, nb // 2, nb - 1]))

    # 1. Frame kinematics (single & multi)
    p_ref, v_ref, a_ref = ab.frame_kinematics(ws, q_np, f_multi, v=v_np, a=a_np, reference=reference)
    pose_m, vel_m, acc_m = jax.jit(
        lambda q, v, a: aj.frame_kinematics(model, q, v, a, f_multi, reference=reference)
    )(q_j, v_j, a_j)
    R_m, t_m = jax.jit(lambda q: aj.frame_placement(model, q, f_multi))(q_j)
    pose_s = jax.jit(lambda q: aj.frame_pose(model, q, f_single))(q_j)
    vel_s = jax.jit(lambda q, v: aj.frame_velocity(model, q, v, f_single, reference=reference))(q_j, v_j)
    acc_s = jax.jit(lambda q, v, a: aj.frame_acceleration(model, q, v, a, f_single, reference=reference))(q_j, v_j, a_j)

    np.testing.assert_allclose(np.asarray(R_m).reshape(B, len(f_multi), 9), p_ref[..., :9], atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(t_m), p_ref[..., 9:], atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(pose_m.value[..., 4:]), p_ref[..., 9:], atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(vel_m), v_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(acc_m), a_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(pose_s.value[..., 4:]), p_ref[:, -1, 9:], atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(vel_s), v_ref[:, -1, :], atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(acc_s), a_ref[:, -1, :], atol=tol, rtol=tol)

    # 2. Frame & body Jacobians (single & multi)
    Jfm_ref = ab.frame_jacobian(ws, q_np, f_multi, reference=reference)
    Jfm = jax.jit(lambda q: aj.frame_jacobian(model, q, f_multi, reference=reference))(q_j)
    Jfs = jax.jit(lambda q: aj.frame_jacobian(model, q, f_single, reference=reference))(q_j)
    np.testing.assert_allclose(np.asarray(Jfm), Jfm_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(Jfs), Jfm_ref[:, -1], atol=tol, rtol=tol)

    Jbm_ref = ab.body_jacobian(ws, q_np, b_multi, reference=reference)
    Jbm = jax.jit(lambda q: aj.body_jacobian(model, q, b_multi, reference=reference))(q_j)
    Jbs = jax.jit(lambda q: aj.body_jacobian(model, q, b_single, reference=reference))(q_j)
    np.testing.assert_allclose(np.asarray(Jbm), Jbm_ref, atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(Jbs), Jbm_ref[:, -1], atol=tol, rtol=tol)

    # Only run reference-independent ops once per (model, dtype, platform)
    if reference == arti.ReferenceFrame.LOCAL:
        # 3. Center of mass (all 3 levels) & COM Jacobian
        c0_ref = ab.center_of_mass(ws, q_np)
        c1_ref, v1_ref = ab.center_of_mass(ws, q_np, v_np)
        c2_ref, v2_ref, a2_ref = ab.center_of_mass(ws, q_np, v_np, a_np)
        Jcom_ref = ab.center_of_mass_jacobian(ws, q_np)

        c0 = jax.jit(lambda q: aj.center_of_mass(model, q))(q_j)
        c1, v1 = jax.jit(lambda q, v: aj.center_of_mass(model, q, v))(q_j, v_j)
        c2, v2, a2 = jax.jit(lambda q, v, a: aj.center_of_mass(model, q, v, a))(q_j, v_j, a_j)
        Jcom = jax.jit(lambda q: aj.center_of_mass_jacobian(model, q))(q_j)

        np.testing.assert_allclose(np.asarray(c0), c0_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(np.asarray(c1), c1_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(np.asarray(v1), v1_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(np.asarray(c2), c2_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(np.asarray(v2), v2_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(np.asarray(a2), a2_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(np.asarray(Jcom), Jcom_ref, atol=tol, rtol=tol)

        # 4. Configuration: integrate, difference, interpolate
        dt = 0.05
        alpha = 0.37
        qi_ref = ab.integrate(ws, q_np, v_np, dt)
        diff_ref = ab.difference(ws, q_np, q2_np)
        interp_ref = ab.interpolate(ws, q_np, q2_np, alpha)

        qi = jax.jit(lambda q, v: aj.integrate(model, q, v, dt))(q_j, v_j)
        diff = jax.jit(lambda q0, q1: aj.difference(model, q0, q1))(q_j, q2_j)
        interp = jax.jit(lambda q0, q1, al: aj.interpolate(model, q0, q1, al))(
            q_j, q2_j, _put(alpha, platform, dtype)
        )
        qi_val = qi.assemble()[0] if isinstance(qi, aj.Configuration) else qi
        interp_val = interp.assemble()[0] if isinstance(interp, aj.Configuration) else interp

        np.testing.assert_allclose(np.asarray(qi_val), qi_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(np.asarray(diff), diff_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(np.asarray(interp_val), interp_ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("platform", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("model_name", ["tree_fixed_mimic", "tree_floating_mimic"])
def test_kinematics_ad_jacfwd_jacrev_and_fd(model_name, dtype, platform):
    model = _make_model(model_name)
    B = 2
    _, q0_np, v0_np, a0_np = _sample_state(model, B, seed=31)
    _, q1_np, _, _ = _sample_state(model, B, seed=47)
    rng = np.random.default_rng(77)

    dq0 = _put(np.zeros((B, model.nv)), platform, dtype)
    dq1 = _put(np.zeros((B, model.nv)), platform, dtype)
    v0 = _put(v0_np, platform, dtype)
    a0 = _put(a0_np, platform, dtype)
    alpha0 = _put(0.42, platform, dtype)

    f_multi = sorted(set([0, model.num_frames // 2, model.num_frames - 1]))
    b_multi = sorted(set([0, model.num_bodies // 2, model.num_bodies - 1]))
    w_f6 = _put(rng.standard_normal((B, len(f_multi), 6)), platform, dtype)
    w_R = _put(rng.standard_normal((B, len(f_multi), 3, 3)), platform, dtype)
    w_t = _put(rng.standard_normal((B, len(f_multi), 3)), platform, dtype)
    w_J = _put(rng.standard_normal((B, len(f_multi), 6, model.nv)), platform, dtype)
    w_Jb = _put(rng.standard_normal((B, len(b_multi), 6, model.nv)), platform, dtype)
    w_3 = _put(rng.standard_normal((B, 3)), platform, dtype)
    w_Jcom = _put(rng.standard_normal((B, 3, model.nv)), platform, dtype)
    w_nv = _put(rng.standard_normal((B, model.nv)), platform, dtype)

    make_q0 = lambda dq: _make_config_from_tangent(model, q0_np, dq)
    make_q1 = lambda dq: _make_config_from_tangent(model, q1_np, dq)

    def _cfg_loss(cfg):
        return jnp.sum(aj.difference(model, make_q0(dq0), cfg) * w_nv)

    cases = [
        ("frame_pose", lambda dq: jnp.sum(aj.log6(aj.frame_pose(model, make_q0(dq), f_multi)) * w_f6), (dq0,)),
        ("frame_placement", lambda dq: (
            lambda R, t: jnp.sum(R * w_R) + jnp.sum(t * w_t)
        )(*aj.frame_placement(model, make_q0(dq), f_multi)), (dq0,)),
        ("frame_kinematics_local", lambda dq, v, a: (
            lambda p, fv, fa: jnp.sum(aj.log6(p) * w_f6) + jnp.sum(fv * w_f6) + jnp.sum(fa * w_f6)
        )(*aj.frame_kinematics(model, make_q0(dq), v, a, f_multi, reference=arti.ReferenceFrame.LOCAL)), (dq0, v0, a0)),
        ("frame_kinematics_lwa", lambda dq, v, a: (
            lambda p, fv, fa: jnp.sum(aj.log6(p) * w_f6) + jnp.sum(fv * w_f6) + jnp.sum(fa * w_f6)
        )(*aj.frame_kinematics(model, make_q0(dq), v, a, f_multi, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)), (dq0, v0, a0)),
        ("frame_kinematics_world", lambda dq, v, a: (
            lambda p, fv, fa: jnp.sum(aj.log6(p) * w_f6) + jnp.sum(fv * w_f6) + jnp.sum(fa * w_f6)
        )(*aj.frame_kinematics(model, make_q0(dq), v, a, f_multi, reference=arti.ReferenceFrame.WORLD)), (dq0, v0, a0)),
        ("frame_jacobian_world", lambda dq: jnp.sum(
            aj.frame_jacobian(model, make_q0(dq), f_multi, reference=arti.ReferenceFrame.WORLD) * w_J
        ), (dq0,)),
        ("body_jacobian_lwa", lambda dq: jnp.sum(
            aj.body_jacobian(model, make_q0(dq), b_multi, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) * w_Jb
        ), (dq0,)),
        ("com_0", lambda dq: jnp.sum(aj.center_of_mass(model, make_q0(dq)) * w_3), (dq0,)),
        ("com_1", lambda dq, v: (
            lambda c, cv: jnp.sum(c * w_3) + jnp.sum(cv * w_3)
        )(*aj.center_of_mass(model, make_q0(dq), v)), (dq0, v0)),
        ("com_2", lambda dq, v, a: (
            lambda c, cv, ca: jnp.sum(c * w_3) + jnp.sum(cv * w_3) + jnp.sum(ca * w_3)
        )(*aj.center_of_mass(model, make_q0(dq), v, a)), (dq0, v0, a0)),
        ("com_jacobian", lambda dq: jnp.sum(aj.center_of_mass_jacobian(model, make_q0(dq)) * w_Jcom), (dq0,)),
        ("integrate", lambda dq, v: _cfg_loss(aj.integrate(model, make_q0(dq), v, dt=0.1)), (dq0, v0)),
        ("difference", lambda d0, d1: jnp.sum(aj.difference(model, make_q0(d0), make_q1(d1)) * w_nv), (dq0, dq1)),
        ("interpolate", lambda d0, d1, al: _cfg_loss(aj.interpolate(model, make_q0(d0), make_q1(d1), al)), (dq0, dq1, alpha0)),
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


@pytest.mark.parametrize("platform", _DEVICES)
def test_multitangent_jacfwd_and_vmap_jacfwd(platform):
    """Verify multi-tangent TangentGroup jacfwd (and vmap(jacfwd)) matches jacrev on CPU & GPU."""
    model = arti.load_urdf(str(ASSETS / "panda/panda.urdf"), constrain_mimic_joints=True)
    B = 3
    _, q_np, v_np, a_np = _sample_state(model, B, seed=55)
    tau_np = a_np * 0.5
    dt = 0.01

    q = _put(q_np, platform, np.float64)
    v = _put(v_np, platform, np.float64)
    a = _put(a_np, platform, np.float64)
    tau = _put(tau_np, platform, np.float64)
    f_multi = [0, model.num_frames - 1]
    b_multi = [1, model.num_bodies - 1]

    # Single-robot jacfwd vs jacrev (triggers TangentGroup K = nv)
    def f_rnea(qi, vi, ai):
        return aj.rnea(model, qi, vi, ai)

    def f_aba(qi, vi, ti):
        return aj.aba(model, qi, vi, ti)

    def f_step(qi, vi, ti):
        qn, vn = aj.step(model, qi, vi, ti, dt)
        return jnp.concatenate([qn, vn], axis=-1)

    def f_fk(qi, vi, ai):
        p, fv, fa = aj.frame_kinematics(model, qi, vi, ai, f_multi, reference=arti.ReferenceFrame.WORLD)
        return jnp.concatenate([aj.log6(p), fv, fa], axis=-1)

    def f_fj(qi):
        return aj.frame_jacobian(model, qi, f_multi, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)

    def f_bj(qi):
        return aj.body_jacobian(model, qi, b_multi, reference=arti.ReferenceFrame.LOCAL)

    def f_com(qi, vi, ai):
        c, cv, ca = aj.center_of_mass(model, qi, vi, ai)
        return jnp.concatenate([c, cv, ca], axis=-1)

    def f_comj(qi):
        return aj.center_of_mass_jacobian(model, qi)

    # Test BOTH single-robot jacfwd AND vmap(jacfwd) over batch B!
    for name, fn, args_batch in [
        ("rnea", f_rnea, (q, v, a)),
        ("aba", f_aba, (q, v, tau)),
        ("step", f_step, (q, v, tau)),
        ("frame_kinematics", f_fk, (q, v, a)),
        ("frame_jacobian", f_fj, (q,)),
        ("body_jacobian", f_bj, (q,)),
        ("center_of_mass", f_com, (q, v, a)),
        ("center_of_mass_jacobian", f_comj, (q,)),
    ]:
        argnums = tuple(range(len(args_batch)))
        # 1. Single robot
        s_args = tuple(x[0] for x in args_batch)
        jf_s = jax.jit(jax.jacfwd(fn, argnums=argnums))(*s_args)
        jr_s = jax.jit(jax.jacrev(fn, argnums=argnums))(*s_args)
        for i, (a_, b_) in enumerate(zip(jf_s, jr_s)):
            np.testing.assert_allclose(
                np.asarray(a_), np.asarray(b_), atol=1e-9, rtol=1e-9,
                err_msg=f"single jacfwd vs jacrev mismatch for {name} arg {i}",
            )
        # 2. vmap(jacfwd) over batch B (triggers outer vmap over grouped JVP!)
        jf_v = jax.jit(jax.vmap(jax.jacfwd(fn, argnums=argnums)))(*args_batch)
        jr_v = jax.jit(jax.vmap(jax.jacrev(fn, argnums=argnums)))(*args_batch)
        for i, (a_, b_) in enumerate(zip(jf_v, jr_v)):
            np.testing.assert_allclose(
                np.asarray(a_), np.asarray(b_), atol=1e-9, rtol=1e-9,
                err_msg=f"vmap(jacfwd) vs vmap(jacrev) mismatch for {name} arg {i}",
            )


@pytest.mark.parametrize("platform", _DEVICES)
def test_interpolate_vmap_over_alpha(platform):
    """Verify interpolate supports vmap over per-robot alpha with gradients."""
    model = make_tree(floating=True, mimic=True, seed=91)
    B = 4
    _, q0_np, _, _ = _sample_state(model, B, seed=12)
    _, q1_np, _, _ = _sample_state(model, B, seed=34)
    alphas = _put(np.linspace(0.1, 0.9, B), platform, np.float64)
    q0 = aj.Configuration.from_q(model, _put(q0_np, platform, np.float64))
    q1 = aj.Configuration.from_q(model, _put(q1_np, platform, np.float64))

    def interp_one(a0, a1, al):
        qi = aj.interpolate(model, a0, a1, al)
        return jnp.sum(aj.difference(model, a0, qi) ** 2)

    g_vmap = jax.jit(jax.vmap(jax.grad(interp_one, argnums=2)))(q0, q1, alphas)
    for i in range(B):
        gi = jax.grad(interp_one, argnums=2)(q0.select(i), q1.select(i), alphas[i])
        np.testing.assert_allclose(np.asarray(g_vmap[i]), np.asarray(gi), atol=1e-9, rtol=1e-9)
