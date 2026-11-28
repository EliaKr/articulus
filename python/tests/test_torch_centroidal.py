import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402
import torch.autograd.forward_ad as fwad  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
COUNT = 3


def fixed_base_model(massive_root=False):
    model = arti.Model()
    model.add_root()
    inertia = arti.Inertia(0.7, np.array([0.05, -0.01, 0.02]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    for i in range(3):
        axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0, 0.0])
        model.add_body(f"link{i}", i, arti.Joint.revolute(axis), placement, inertia)
    if massive_root:
        model = model.with_inertia(0, arti.Inertia(5.0, np.array([0.3, 0.1, 0.2]), np.eye(3) * 0.1))
    return model


def mimic_model():
    model = arti.Model()
    model.add_root()
    inertia = arti.Inertia(0.7, np.array([0.05, -0.01, 0.02]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    a = model.add_body("a", 0, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), placement, inertia)
    model.add_body("b", a, arti.Joint.revolute(np.array([1.0, 0.0, 0.0])), placement, inertia)
    follower = model.add_mimic_body("c", a, arti.Joint.revolute(np.array([0.0, 1.0, 0.0])), placement,
                                    a, 0.5, 0.1, inertia)
    model.add_body("d", follower, arti.Joint.revolute(np.array([1.0, 0.0, 0.0])), placement, inertia)
    return model


MODELS = {"fixed": fixed_base_model, "massive_root": lambda: fixed_base_model(True), "mimic": mimic_model}


def leaf(shape, device, seed, dtype=torch.float64):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(-1, 1, shape), dtype=dtype, device=device, requires_grad=True)


def to_numpy(tensor):
    return tensor.detach().cpu().numpy()


# name, the op, its extra inputs as (key, dimension), and the scalar reference of one robot.
def operations(model):
    nv = model.nv
    return {
        "nonlinear_effects": (at.nonlinear_effects, [nv], lambda q, v: arti.nonlinear_effects(model, q, v)),
        "generalized_gravity": (at.generalized_gravity, [], lambda q: arti.generalized_gravity(model, q)),
        "potential_energy": (at.potential_energy, [], lambda q: arti.potential_energy(model, q)),
        "kinetic_energy": (at.kinetic_energy, [nv], lambda q, v: arti.kinetic_energy(model, q, v)),
        "coriolis_matrix": (at.coriolis_matrix, [nv], lambda q, v: arti.coriolis_matrix(model, q, v)),
        "coriolis_matvec": (at.coriolis_matvec, [nv, nv], lambda q, v, x: arti.coriolis_matvec(model, q, v, x)),
        "coriolis_transpose_matvec": (at.coriolis_transpose_matvec, [nv, nv],
                                      lambda q, v, x: arti.coriolis_transpose_matvec(model, q, v, x)),
        "centroidal_momentum": (at.centroidal_momentum, [nv], lambda q, v: arti.centroidal_momentum(model, q, v)),
        "centroidal_momentum_time_variation": (
            at.centroidal_momentum_time_variation, [nv, nv],
            lambda q, v, a: arti.centroidal_momentum_time_variation(model, q, v, a)[1]),
        "centroidal_map": (at.centroidal_map, [], lambda q: arti.centroidal_map(model, q)),
        "centroidal_map_matvec": (at.centroidal_map_matvec, [nv], lambda q, x: arti.centroidal_map_matvec(model, q, x)),
        "centroidal_map_transpose_matvec": (at.centroidal_map_transpose_matvec, [6],
                                            lambda q, f: arti.centroidal_map_transpose_matvec(model, q, f)),
        "centroidal_map_time_variation": (at.centroidal_map_time_variation, [nv],
                                          lambda q, v: arti.centroidal_map_time_variation(model, q, v)),
        "centroidal_map_time_variation_matvec": (
            at.centroidal_map_time_variation_matvec, [nv, nv],
            lambda q, v, x: arti.centroidal_map_time_variation_matvec(model, q, v, x)),
        "centroidal_map_time_variation_transpose_matvec": (
            at.centroidal_map_time_variation_transpose_matvec, [nv, 6],
            lambda q, v, f: arti.centroidal_map_time_variation_transpose_matvec(model, q, v, f)),
    }


NAMES = list(operations(fixed_base_model()))


def inputs_of(model, dims, device, dtype=torch.float64):
    q = leaf((COUNT, model.nv), device, 1, dtype)
    return q, [leaf((COUNT, dim), device, 2 + k, dtype) for k, dim in enumerate(dims)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", list(MODELS))
@pytest.mark.parametrize("name", NAMES)
def test_values_gradient_and_forward_mode(device, kind, name):
    model = MODELS[kind]()
    op, dims, reference = operations(model)[name]
    q, extras = inputs_of(model, dims, device)
    result = op(model, q, *extras)
    for robot in range(COUNT):
        expected = reference(to_numpy(q)[robot], *[to_numpy(e)[robot] for e in extras])
        np.testing.assert_allclose(to_numpy(result)[robot], expected, atol=1e-10)
    assert torch.autograd.gradcheck(lambda *args: op(model, *args), (q, *extras), eps=1e-6, atol=1e-5, rtol=1e-4)

    directions = [leaf(tuple(x.shape), device, 20 + k).detach() for k, x in enumerate((q, *extras))]
    with fwad.dual_level():
        duals = [fwad.make_dual(x.detach(), d) for x, d in zip((q, *extras), directions)]
        tangent = fwad.unpack_dual(op(model, *duals)).tangent
    step = 1e-6
    plus = op(model, *[(x + step * d).detach() for x, d in zip((q, *extras), directions)])
    minus = op(model, *[(x - step * d).detach() for x, d in zip((q, *extras), directions)])
    np.testing.assert_allclose(to_numpy(tangent), to_numpy((plus - minus) / (2 * step)), atol=2e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_float32(device, name):
    model = fixed_base_model().to_float32()
    op, dims, _ = operations(model)[name]
    q, extras = inputs_of(model, dims, device, torch.float32)
    result = op(model, q, *extras)
    assert result.dtype == torch.float32
    result.sum().backward()
    assert q.grad is not None and q.grad.dtype == torch.float32


@pytest.mark.parametrize("device", DEVICES)
def test_nonlinear_effects_is_rnea_at_zero_acceleration(device):
    model = fixed_base_model().with_damping(np.full(3, 0.4))
    q, (v,) = inputs_of(model, [model.nv], device)
    zero = torch.zeros_like(v)
    np.testing.assert_allclose(to_numpy(at.nonlinear_effects(model, q, v)), to_numpy(at.rnea(model, q, v, zero)), atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_each_robot_has_its_own_parameters(device):
    model = fixed_base_model()
    workspace = at.make_workspace(model, COUNT, device=device)
    masses = np.array([[model.inertia(b).mass * (1.0 + robot + b / 5.0) for b in range(model.num_bodies)] for robot in range(COUNT)])
    coms = np.stack([[model.inertia(b).com for b in range(model.num_bodies)]] * COUNT)
    inertias = np.stack([[model.inertia(b).inertia_com for b in range(model.num_bodies)]] * COUNT)
    at.upload_inertias(workspace, masses, coms, inertias)
    q, (v,) = inputs_of(model, [model.nv], device)
    h = at.centroidal_momentum(model, q, v, workspace=workspace)
    cotangent = torch.tensor([0.3, -0.2, 0.5, 0.1, 0.7, -0.4], dtype=torch.float64, device=q.device)
    (h * cotangent).sum().backward()
    for i in range(COUNT):
        robot = model.with_inertias([arti.Inertia(masses[i, b], coms[i, b], inertias[i, b]) for b in range(model.num_bodies)])
        q_i, v_i = to_numpy(q)[i], to_numpy(v)[i]
        np.testing.assert_allclose(to_numpy(h)[i], arti.centroidal_momentum(robot, q_i, v_i), atol=1e-10)
        _, v_bar, _ = arti.centroidal_momentum_vjp(robot, q_i, v_i, to_numpy(cotangent))
        np.testing.assert_allclose(to_numpy(v.grad)[i], v_bar, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_floating_base_through_a_configuration(device):
    model = arti.Model()
    inertia = arti.Inertia(0.7, np.array([0.05, 0, 0]), np.eye(3) * 0.02)
    base = model.add_free_floating_base("base", arti.Inertia(2.0, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    model.add_body("leg", base, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), placement, inertia)
    xi = leaf((COUNT, 6), device, 1)
    angle = leaf((COUNT, 1), device, 2)
    v = leaf((COUNT, model.nv), device, 3)

    def momentum(xi, angle, v):
        config = at.Configuration(model)
        config[1] = at.SE3.exp(xi)
        config[2] = angle
        return at.centroidal_momentum(model, config, v)

    assert torch.autograd.gradcheck(momentum, (xi, angle, v), eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op_name", ["centroidal_map_matvec", "centroidal_map_transpose_matvec",
                                     "centroidal_momentum_time_variation",
                                     "nonlinear_effects", "generalized_gravity",
                                     "potential_energy", "kinetic_energy"])
def test_kept_center_reuse_and_parameter_mutation(device, op_name):
    """Kept-state product ops match the recomputed path across interleaved workspace calls and
    raise if per-robot parameters are mutated between forward and backward."""
    model = fixed_base_model()
    workspace = at.make_workspace(model, COUNT, device=device)
    extra_dims = {
        "centroidal_map_matvec": [model.nv],
        "centroidal_map_transpose_matvec": [6],
        "centroidal_momentum_time_variation": [model.nv, model.nv],
        "nonlinear_effects": [model.nv],
        "generalized_gravity": [],
        "potential_energy": [],
        "kinetic_energy": [model.nv],
    }[op_name]
    op = getattr(at, op_name)

    def run_with_flag(keep_state):
        q = leaf((COUNT, model.nv), device, 31)
        extras = [leaf((COUNT, d), device, 32 + k) for k, d in enumerate(extra_dims)]
        q_other = leaf((COUNT, model.nv), device, 35).detach()
        extras_other = [leaf((COUNT, d), device, 36 + k).detach() for k, d in enumerate(extra_dims)]
        old = at._KEEP_FORWARD_STATE
        at._KEEP_FORWARD_STATE = keep_state
        try:
            y = op(model, q, *extras, workspace=workspace)
            # Overwrite workspace scratch with a different call before backward.
            _ = op(model, q_other, *extras_other, workspace=workspace)
            weight = leaf(tuple(y.shape), device, 39).detach()
            (y * weight).sum().backward()
            return to_numpy(y), to_numpy(q.grad), [to_numpy(e.grad) for e in extras]
        finally:
            at._KEEP_FORWARD_STATE = old

    y_ref, qg_ref, eg_ref = run_with_flag(False)
    y_kept, qg_kept, eg_kept = run_with_flag(True)
    np.testing.assert_allclose(y_kept, y_ref, atol=1e-12)
    np.testing.assert_allclose(qg_kept, qg_ref, atol=1e-10)
    for g_kept, g_ref in zip(eg_kept, eg_ref):
        np.testing.assert_allclose(g_kept, g_ref, atol=1e-10)

    # Mutating per-robot parameters between forward and backward must raise.
    q = leaf((COUNT, model.nv), device, 41)
    extras = [leaf((COUNT, d), device, 42 + k) for k, d in enumerate(extra_dims)]
    y = op(model, q, *extras, workspace=workspace)
    masses = np.full((COUNT, model.num_bodies), 1.5)
    coms = np.stack([[model.inertia(b).com for b in range(model.num_bodies)]] * COUNT)
    inertias = np.stack([[model.inertia(b).inertia_com for b in range(model.num_bodies)]] * COUNT)
    at.upload_inertias(workspace, masses, coms, inertias)
    with pytest.raises(RuntimeError, match="parameters changed"):
        y.sum().backward()
