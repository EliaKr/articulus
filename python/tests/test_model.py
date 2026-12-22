import numpy as np
import pytest

import articulus as arti
from conftest import make_tree


def one_link(dtype_model=arti.Model):
    model = dtype_model()
    model.add_root()
    inertia = arti.Inertia(2.0, np.array([1.0, 0, 0]), np.eye(3) * 0.1)
    model.add_body("link", 0, arti.Joint.revolute(np.array([0, 0, 1.0])), np.eye(4), inertia)
    return model


def test_building_and_metadata():
    model = one_link()
    tool = np.eye(4)
    tool[0, 3] = 1.0
    frame = model.add_frame("tool", 1, tool)
    assert (model.num_bodies, model.num_frames, model.nq, model.nv) == (2, 1, 1, 1)
    assert frame == 0 and model.frame_index("tool") == 0 and model.body_index("link") == 1
    assert model.body_names == ["universe", "link"] and model.frame_names == ["tool"]
    assert model.parents.tolist() == [-1, 0]
    assert model.q_index.tolist() == [-1, 0] and model.v_index.tolist() == [-1, 0]
    assert model.joint_kinds == ["fixed", "revolute"]
    assert model.inertia(1).mass == 2.0
    np.testing.assert_allclose(model.inertia(1).com, [1, 0, 0])
    np.testing.assert_allclose(model.gravity, [0, 0, -9.81])
    heavier = model.with_gravity(np.array([0.0, 0.0, -1.0]))
    np.testing.assert_allclose(heavier.gravity, [0, 0, -1])
    np.testing.assert_allclose(model.gravity, [0, 0, -9.81])
    assert "bodies=2" in repr(model)


def test_gravity_torque_of_a_pendulum():
    # A 2 kg mass 1 m from a hinge about z with gravity along -y: gravity's torque is -20 N m, so the
    # joint must supply +20 N m to hold it (RNEA returns the joint torque).
    model = one_link().with_gravity(np.array([0.0, -10.0, 0.0]))
    tau = arti.rnea(model, np.array([0.0]), np.array([0.0]), np.array([0.0]))
    np.testing.assert_allclose(tau, [20.0], atol=1e-12)
    # The joint inertia about the axis is I + m d^2 = 0.1 + 2.
    acc = arti.aba(model, np.array([0.0]), np.array([0.0]), np.array([1.0]) + tau)
    np.testing.assert_allclose(acc, [1.0 / 2.1], rtol=1e-12)


def test_errors_are_python_exceptions():
    model = one_link()
    with pytest.raises(RuntimeError):
        model.add_root()  # a second root: std::logic_error becomes RuntimeError
    with pytest.raises((IndexError, ValueError)):
        model.body_index("missing")
    with pytest.raises(ValueError):
        model.add_body("bad", 0, arti.Joint.revolute(np.array([0, 0, 1.0])), np.eye(3))
    with pytest.raises(IndexError):
        model.inertia(7)
    with pytest.raises(ValueError):
        arti.Joint.revolute(np.array([1.0, 0.0]))


def test_workspace_survives_model_changes():
    model = one_link()
    arti.rnea(model, np.zeros(1), np.zeros(1), np.zeros(1))  # creates the default workspace
    model.add_body("second", 1, arti.Joint.prismatic(np.array([1.0, 0, 0])), np.eye(4))
    tau = arti.rnea(model, np.zeros(2), np.zeros(2), np.zeros(2))  # must not use the stale one
    assert tau.shape == (2,)


def test_precision_conversion():
    model = make_tree(3, floating=True)
    single = model.to_float32()
    assert isinstance(single, arti.Model32)
    assert (single.nq, single.nv, single.num_bodies) == (model.nq, model.nv, model.num_bodies)
    back = single.to_float64()
    assert isinstance(back, arti.Model) and back.nv == model.nv
    assert single.gravity.dtype == np.float32 and model.gravity.dtype == np.float64


def test_joint_kinds_cover_every_kind():
    model = arti.Model()
    base = model.add_free_floating_base(
        "base", arti.Inertia(2.0, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
    inertia = arti.Inertia(0.5, np.array([0.05, 0, 0]), np.eye(3) * 0.01)
    axis = np.array([0.0, 0.0, 1.0])
    placement = np.eye(4)
    joints = {
        "revolute": arti.Joint.revolute(axis),
        "continuous": arti.Joint.continuous(axis),
        "prismatic": arti.Joint.prismatic(axis),
        "so3": arti.Joint.so3(),
        "se2": arti.Joint.se2(),
        "se3": arti.Joint.se3(),
    }
    for name, joint in joints.items():
        model.add_body(name, base, joint, placement, inertia)

    kinds = model.joint_kinds
    assert kinds[0] == "fixed" and kinds[1] == "se3"   # universe, floating base
    for name, kind in joints.items():
        body = model.body_index(name)
        assert kinds[body] == name, f"body {name}: expected kind {name!r}, got {kinds[body]!r}"


def test_mimic_table_and_independent_copy():
    model = make_tree(1, mimic=True)
    table = model.mimic_joints()
    assert len(table) == model.num_mimic_joints > 0
    body, source, multiplier, offset = table[0]
    assert source < body and multiplier != 0
    full = model.independent_copy()
    assert full.num_mimic_joints == 0 and full.nv == model.nv + model.num_mimic_joints
    assert model.q_index[body] == -1


def test_urdf_loading(go2_path):
    model = arti.load_urdf(go2_path)
    assert model.nv == 12 and model.num_frames > 0 and "FL_hip_joint" in [model.joint_name(i) for i in range(model.num_bodies)]
    floating = arti.load_urdf(go2_path, free_floating_base=True)
    assert floating.nv == 18 and floating.nq == 19
    with open(go2_path) as handle:
        parsed = arti.parse_urdf(handle.read(), merge_fixed_joints=False)
    assert parsed.nv == 12 and parsed.num_bodies > model.num_bodies
    with pytest.raises(RuntimeError):
        arti.load_urdf("/nonexistent/robot.urdf")
    with pytest.raises(ValueError):
        arti.parse_urdf("<robot>")
