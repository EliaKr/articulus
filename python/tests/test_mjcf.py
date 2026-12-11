"""Tests for the MuJoCo XML (MJCF) loader in Python and PyTorch."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import articulus as arti

pytestmark = pytest.mark.skipif(not getattr(arti, "has_mjcf", False), reason="MJCF support not built")

_TWO_LINK_MJCF = """
<mujoco model="two_link">
  <compiler angle="degree"/>
  <option gravity="0 0 -9.81"/>
  <default>
    <joint damping="0.2" armature="0.05"/>
  </default>
  <worldbody>
    <body name="link1" pos="0 0 0.5">
      <inertial pos="0.1 0 0" mass="2.0" diaginertia="0.04 0.05 0.06"/>
      <joint name="j1" type="hinge" axis="0 1 0" range="-90 90"/>
      <body name="link2" pos="0.4 0 0">
        <inertial pos="0.15 0 0" mass="1.2" fullinertia="0.02 0.03 0.04 0.002 -0.001 0.003"/>
        <joint name="j2" type="hinge" axis="0 1 0" range="-120 120" frictionloss="0.1"/>
        <site name="ee" pos="0.3 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="j1" ctrlrange="-1 1" gear="40"/>
    <general joint="j2" forcerange="-25 25"/>
  </actuator>
</mujoco>
"""


def test_parse_mjcf_kinematics_dynamics_and_limits():
    model = arti.parse_mjcf(_TWO_LINK_MJCF, apply_joint_dynamics=True)
    assert model.nq == 2 and model.nv == 2
    assert model.frame_index("ee") >= 0
    np.testing.assert_allclose(model.lower_q_limits, [-0.5 * math.pi, -2.0 * math.pi / 3.0], atol=1e-12)
    np.testing.assert_allclose(model.upper_q_limits, [0.5 * math.pi, 2.0 * math.pi / 3.0], atol=1e-12)
    np.testing.assert_allclose(model.effort_limits, [40.0, 25.0], atol=1e-12)

    q = np.array([0.3, -0.5], dtype=np.float64)
    v = np.array([-0.4, 0.7], dtype=np.float64)
    a = np.array([1.1, -0.9], dtype=np.float64)
    tau = arti.rnea(model, q, v, a)
    a_rec = arti.aba(model, q, v, tau)
    np.testing.assert_allclose(a_rec, a, atol=1e-12)


def test_load_mjcf_with_include(tmp_path: Path):
    (tmp_path / "body.xml").write_text(
        '<mujoco><worldbody><body name="b" pos="0 0 1">'
        '<geom type="box" size="0.1 0.1 0.1" mass="3.0"/>'
        '<joint name="j" type="slide" axis="0 0 1"/>'
        "</body></worldbody></mujoco>"
    )
    main = tmp_path / "scene.xml"
    main.write_text('<mujoco model="s"><include file="body.xml"/></mujoco>')
    model = arti.load_mjcf(str(main))
    assert model.nq == 1 and model.nv == 1
    assert math.isclose(model.inertia(model.body_index("b")).mass, 3.0, rel_tol=1e-12)


def test_mjcf_pytorch_differentiable():
    torch = pytest.importorskip("torch")
    import articulus.torch as at

    model = arti.parse_mjcf(_TWO_LINK_MJCF)
    q = torch.tensor([[0.2, -0.4], [-0.3, 0.5]], dtype=torch.float64, requires_grad=True)
    v = torch.tensor([[0.1, -0.2], [0.3, 0.1]], dtype=torch.float64, requires_grad=True)
    tau = torch.tensor([[1.0, -0.5], [-0.2, 0.8]], dtype=torch.float64, requires_grad=True)
    a = at.aba(model, q, v, tau)
    a.square().sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()
    assert tau.grad is not None and torch.isfinite(tau.grad).all()


_MJCF_ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "mjcf"


@pytest.mark.parametrize(
    "rel_path,kwargs,nq,nv,mimics,frame_name",
    [
        ("go2/go2.xml", {}, 19, 18, 0, "imu"),
        ("panda/panda.xml", {"constrain_mimic_joints": True}, 8, 8, 1, "hand"),
        ("ur5e/ur5e.xml", {}, 6, 6, 0, "attachment_site"),
        ("humanoid/humanoid.xml", {}, 28, 27, 0, "head"),
    ],
)
def test_official_menagerie_models(rel_path, kwargs, nq, nv, mimics, frame_name):
    path = _MJCF_ASSET_DIR / rel_path
    assert path.is_file(), f"Missing MJCF fixture: {path}"
    model = arti.load_mjcf(str(path), apply_joint_dynamics=True, **kwargs)
    assert model.nq == nq and model.nv == nv
    assert len(model.mimic_joints()) == mimics
    assert model.frame_index(frame_name) >= 0

    rng = np.random.default_rng(42)
    q0 = np.asarray(arti.neutral(model), dtype=np.float64)
    dq = rng.normal(0.0, 0.2, size=nv)
    q = np.asarray(arti.integrate(model, q0, dq, 1.0), dtype=np.float64)
    v = rng.normal(0.0, 0.3, size=nv)
    a = rng.normal(0.0, 0.4, size=nv)

    # Scalar RNEA <-> ABA
    tau = arti.rnea(model, q, v, a)
    a_rec = arti.aba(model, q, v, tau)
    np.testing.assert_allclose(a_rec, a, atol=1e-11)

    # SIMD batch parity
    B = 8
    ws = arti.batch.BatchWorkspace(model, B)
    qs = np.repeat(q[None, :], B, axis=0)
    vs = np.repeat(v[None, :], B, axis=0)
    accs = np.repeat(a[None, :], B, axis=0)
    taus_b = arti.batch.rnea(ws, qs, vs, accs)
    a_b = arti.batch.aba(ws, qs, vs, taus_b)
    np.testing.assert_allclose(a_b, accs, atol=1e-11)

    # PyTorch differentiable forward + backward (CPU and CUDA if available)
    torch = pytest.importorskip("torch")
    import articulus.torch as at

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() and arti.cuda is not None else [])
    for dev in devices:
        q_raw = torch.tensor(qs[:4], device=dev, dtype=torch.float64)
        dq_zero = torch.zeros((4, nv), device=dev, dtype=torch.float64, requires_grad=True)
        q_base = (
            at.Configuration.from_blocks(model, at.SE3.from_value(q_raw[:, :7]), q_raw[:, 7:])
            if nq != nv
            else q_raw
        )
        q_in = at.integrate(model, q_base, dq_zero, 1.0)
        vt = torch.tensor(vs[:4], device=dev, dtype=torch.float64, requires_grad=True)
        tt = torch.tensor(taus_b[:4], device=dev, dtype=torch.float64, requires_grad=True)
        at_out = at.aba(model, q_in, vt, tt)
        np.testing.assert_allclose(at_out.detach().cpu().numpy(), accs[:4], atol=1e-11)
        at_out.square().sum().backward()
        assert torch.isfinite(dq_zero.grad).all() and torch.isfinite(vt.grad).all() and torch.isfinite(tt.grad).all()
