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
