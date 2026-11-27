import locale

import numpy as np
import pytest

import articulus as arti
import articulus.batch as batch
from conftest import make_tree, needs_validation


def chain_urdf(mass="1", massless_tip=False, multiplier=None):
    inertial = (f'<inertial><mass value="{mass}"/>'
                '<inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>')
    limit = '<limit lower="-1" upper="1" effort="1" velocity="1"/>'
    mimic = f'<mimic joint="j1" multiplier="{multiplier}"/>' if multiplier is not None else ""
    return (f'<robot name="t"><link name="base"/><link name="l1">{inertial}</link>'
            f'<link name="tip">{"" if massless_tip else inertial}</link>'
            f'<joint name="j1" type="revolute"><parent link="base"/><child link="l1"/>'
            f'<axis xyz="0 0 1"/>{limit}</joint>'
            f'<joint name="j2" type="revolute"><parent link="l1"/><child link="tip"/>'
            f'<origin xyz="0.3 0 0"/><axis xyz="0 1 0"/>{limit}{mimic}</joint></robot>')


# ---- out= shape ----------------------------------------------------------------------------


def test_out_with_the_wrong_shape_is_rejected():
    model = make_tree(0, floating=True, mimic=False)
    q = arti.random_configuration(model, seed=0)
    z = np.zeros(model.nv)
    canary = np.full(4 * model.nv, -999.0)
    with pytest.raises(ValueError, match="out has shape"):
        arti.rnea(model, q, z, z, out=canary[:2])
    assert (canary == -999.0).all()
    with pytest.raises(ValueError, match="out has shape"):
        arti.rnea(model, q, z, z, out=np.empty(model.nv + 1))
    with pytest.raises(ValueError, match="out has shape"):
        arti.crba(model, q, out=np.empty((2, 2)))
    with pytest.raises(ValueError, match="out has shape"):
        arti.frame_jacobian(model, q, 0, out=np.empty((model.nv, 6), order="F"))
    # The right shape is still written in place.
    tau = np.empty(model.nv)
    assert arti.rnea(model, q, z, z, out=tau) is tau


# ---- URDF numbers --------------------------------------------------------------------------


@pytest.mark.skipif(not arti.has_urdf, reason="the URDF loader is not built")
@pytest.mark.parametrize("text", ["1,5", "2kg", "1.5.2", ""])
def test_urdf_rejects_malformed_numbers(text):
    with pytest.raises(ValueError, match="Malformed URDF numeric attribute"):
        arti.parse_urdf(chain_urdf(text))


@pytest.mark.skipif(not arti.has_urdf, reason="the URDF loader is not built")
def test_urdf_rejects_a_malformed_mimic_multiplier():
    with pytest.raises(ValueError, match="multiplier"):
        arti.parse_urdf(chain_urdf(multiplier="2x"), constrain_mimic_joints=True)
    model = arti.parse_urdf(chain_urdf(multiplier=" 2 "), constrain_mimic_joints=True)
    assert model.nq == 1


@pytest.mark.skipif(not arti.has_urdf, reason="the URDF loader is not built")
def test_urdf_mimic_error_names_the_options():
    with pytest.raises(ValueError, match="allow_mimic_joints or constrain_mimic_joints option"):
        arti.parse_urdf(chain_urdf(multiplier="2"))


@pytest.mark.skipif(not arti.has_urdf, reason="the URDF loader is not built")
def test_urdf_numbers_do_not_depend_on_the_locale():
    previous = locale.setlocale(locale.LC_ALL)
    for name in ["de_DE.UTF-8", "de_DE.utf8", "el_GR.UTF-8", "el_GR.utf8", "en_DK.utf8"]:
        try:
            locale.setlocale(locale.LC_ALL, name)
        except locale.Error:
            continue
        try:
            mass = arti.total_mass(arti.parse_urdf(chain_urdf("1.5")))
        finally:
            locale.setlocale(locale.LC_ALL, previous)
        assert mass == 3.0
        return
    pytest.skip("no locale with a comma decimal separator is installed")


# ---- singular joint-space inertia ----------------------------------------------------------


@pytest.mark.skipif(not arti.has_urdf, reason="the URDF loader is not built")
def test_massless_link_on_a_moving_joint_is_rejected_at_load():
    with pytest.raises(ValueError, match="body 'tip'"):
        arti.parse_urdf(chain_urdf(massless_tip=True))
    model = arti.parse_urdf(chain_urdf(massless_tip=True), check_inertia=False)
    assert model.nv == 2
    with pytest.raises(ValueError, match="joint-space inertia is singular"):
        arti.check_joint_space_inertia(model)
    arti.check_joint_space_inertia(arti.parse_urdf(chain_urdf()))


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("mimic", [False, True])
def test_check_joint_space_inertia_accepts_regular_models(floating, mimic):
    arti.check_joint_space_inertia(make_tree(1, floating=floating, mimic=mimic))


# ---- input sizes (only with runtime validation) --------------------------------------------


@needs_validation
def test_scalar_input_sizes_are_checked():
    model = make_tree(0, floating=True, mimic=False)
    q = arti.random_configuration(model, seed=0)
    z = np.zeros(model.nv)
    with pytest.raises(ValueError, match="q has"):
        arti.rnea(model, q[:-1], z, z)
    with pytest.raises(ValueError, match="q has"):
        arti.rnea(model, np.r_[q, 0.0], z, z)
    with pytest.raises(ValueError, match="a has"):
        arti.rnea(model, q, z, z[:-1])
    with pytest.raises(ValueError, match="tau has"):
        arti.aba(model, q, z, np.r_[z, 0.0])
    with pytest.raises(ValueError, match="dq has"):
        arti.rnea_jvp(model, q, z, z, z[:-1], z, z)
    with pytest.raises(ValueError, match="external_forces has shape"):
        arti.rnea(model, q, z, z, external_forces=np.zeros((model.num_bodies + 1, 6)))
    with pytest.raises(IndexError):
        arti.frame_jacobian(model, q, -1)
    with pytest.raises(IndexError):
        arti.frame_jacobian(model, q, 10**6)


@needs_validation
def test_batch_input_sizes_are_checked():
    model = make_tree(0, floating=True, mimic=False)
    ws = batch.BatchWorkspace(model, 4)
    q = np.stack([arti.random_configuration(model, seed=i) for i in range(4)])
    z = np.zeros((4, model.nv))
    with pytest.raises(ValueError, match="q has shape"):
        batch.rnea(ws, q[:, :-1], z, z)
    with pytest.raises(ValueError, match="q has shape"):
        batch.rnea(ws, q[:3], z, z)
    with pytest.raises(ValueError, match="v has shape"):
        batch.frame_kinematics(ws, q, [0], v=z[:, :-1])


# ---- a model changed after its workspaces were made ----------------------------------------


def add_link(model):
    return model.add_body(f"extra{model.num_bodies}", model.num_bodies - 1,
                          arti.Joint.revolute(np.array([0, 0, 1.0])), np.eye(4),
                          arti.Inertia(1.0, np.zeros(3), np.eye(3) * 0.1))


def test_workspaces_of_a_changed_model_are_rejected():
    model = make_tree(0, mimic=False)
    workspace = arti.Workspace(model)
    ws = batch.BatchWorkspace(model, 3)
    add_link(model)
    q = arti.random_configuration(model, seed=0)
    with pytest.raises(ValueError, match="changed structure"):
        arti.crba(model, q, workspace=workspace)
    with pytest.raises(ValueError, match="changed structure"):
        batch.crba(ws, np.tile(q, (3, 1)))
    # New ones, and the model's own defaults, follow the new structure.
    np.testing.assert_allclose(arti.crba(model, q, workspace=arti.Workspace(model)),
                               arti.crba(model, q), atol=1e-12)
    np.testing.assert_allclose(batch.crba(batch.BatchWorkspace(model, 3), np.tile(q, (3, 1)))[0],
                               arti.crba(model, q), atol=1e-12)


def revolute_chain(count):
    model = arti.Model()
    model.add_root()
    for _ in range(count):
        add_link(model)
    return model


def test_torch_caches_follow_a_changed_model():
    torch = pytest.importorskip("torch")
    import articulus.torch as at
    model = revolute_chain(2)
    zeros = torch.zeros(4, model.nv, dtype=torch.float64)
    at.aba(model, zeros, zeros, zeros)    # cached for two links
    add_link(model)
    q = 0.1 * torch.arange(4 * model.nv, dtype=torch.float64).reshape(4, model.nv)
    torch.testing.assert_close(at.aba(model, q, q, q), at.aba(revolute_chain(3), q, q, q))


# ---- batch, dtype and shape agreement of the torch inputs ----------------------------------


@needs_validation
def test_torch_inputs_must_share_the_batch_and_dtype():
    torch = pytest.importorskip("torch")
    import articulus.torch as at
    model = revolute_chain(3)
    q = torch.zeros(4, model.nv, dtype=torch.float64)
    with pytest.raises(ValueError, match="batch of 8"):
        at.aba(model, q, torch.zeros(8, model.nv, dtype=torch.float64), q)
    with pytest.raises(ValueError, match="float32"):
        at.aba(model, q, q.float(), q)


@needs_validation
def test_torch_manifold_operands_must_share_the_batch():
    torch = pytest.importorskip("torch")
    import articulus.torch as at
    a = at.SE3.exp(torch.zeros(4, 6, dtype=torch.float64))
    b = at.SE3.exp(torch.zeros(8, 6, dtype=torch.float64))
    with pytest.raises(ValueError, match="same batch shape"):
        a.compose(b)
    with pytest.raises(ValueError, match="same batch shape"):
        a.act(torch.zeros(8, 3, dtype=torch.float64))
    with pytest.raises(ValueError, match="same batch shape"):
        at.log6(a, b)


# ---- the contact set of a graph lives until its backward -----------------------------------


@pytest.mark.skipif(not arti.has_urdf, reason="the URDF loader is not built")
def test_temporary_contact_set_survives_until_backward(go2_path):
    torch = pytest.importorskip("torch")
    import gc
    import articulus.torch as at
    model = arti.load_urdf(go2_path)
    q = torch.zeros(16, model.nq, dtype=torch.float64, requires_grad=True)
    z = torch.zeros(16, model.nv, dtype=torch.float64)
    acceleration = at.contact_acceleration(
        model, arti.ContactSet(model, [("FL_foot", arti.ContactKind.POINT)]), q, z, z)
    gc.collect()
    at.aba(model, z[:4], z[:4], z[:4])     # a cache miss drops what nothing else holds
    acceleration.sum().backward()
    assert torch.isfinite(q.grad).all()


# ---- viewer configuration size -------------------------------------------------------------


@pytest.mark.skipif(arti.viz is None, reason="the viewer is not built")
def test_viewer_checks_the_configuration_size():
    model = make_tree(0, mimic=False)
    viewer = arti.viz.Viewer(model, port=0)
    with pytest.raises(ValueError, match="nq"):
        viewer.update(np.zeros(model.nq - 1))
    with pytest.raises(ValueError, match="nq"):
        viewer.update_model(0, np.zeros(model.nq + 1))
    with pytest.raises(IndexError):
        viewer.update_model(1, np.zeros(model.nq))
    viewer.update(np.zeros(model.nq))
