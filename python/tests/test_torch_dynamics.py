import subprocess
import sys

import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402


def floating_base_model(leg_count=2):
    model = arti.Model()
    base = model.add_free_floating_base(
        "base", arti.Inertia(2.0, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
    inertia = arti.Inertia(0.7, np.array([0.05, 0, 0]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    for i in range(leg_count):
        axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0, 0.0])
        model.add_body(f"leg{i}", base, arti.Joint.revolute(axis), placement, inertia)
    return model


def fixed_base_model(count=3):
    model = arti.Model()
    model.add_root()
    inertia = arti.Inertia(0.7, np.array([0.05, 0, 0]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    for i in range(count):
        axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0, 0.0])
        parent = 0 if i == 0 else model.num_bodies - 1
        model.add_body(f"link{i}", parent, arti.Joint.revolute(axis), placement, inertia)
    return model


def leaf(shape, seed):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(-1, 1, shape), dtype=torch.float64, requires_grad=True)


def build_config(model, xi, angles):
    config = at.Configuration(model)
    config[1] = at.SE3.exp(xi)
    for i, angle in enumerate(angles):
        config[2 + i] = angle
    return config


# ---- Configuration bookkeeping -----------------------------------------------------------------


def test_configuration_assemble_matches_batch_module():
    model = floating_base_model(2)
    n = 4
    xi = leaf((n, 6), 1)
    a0, a1 = leaf((n, 1), 2), leaf((n, 1), 3)
    config = build_config(model, xi, [a0, a1])

    value, carrier = config.assemble()
    assert value.shape == (n, model.nq) and carrier.shape == (n, model.nv)

    expected_pose = arti.manifold.se3_exp(xi.detach().numpy())
    np.testing.assert_allclose(value.detach().numpy()[:, :7], expected_pose, atol=1e-9)
    np.testing.assert_allclose(value.detach().numpy()[:, 7], a0.detach().numpy()[:, 0], atol=1e-12)
    np.testing.assert_allclose(value.detach().numpy()[:, 8], a1.detach().numpy()[:, 0], atol=1e-12)


def test_configuration_missing_value_raises():
    model = floating_base_model(1)
    config = at.Configuration(model)
    config[1] = at.SE3.exp(leaf((2, 6), 4))
    with pytest.raises(ValueError, match="missing a value"):
        config.assemble()


def test_configuration_wrong_type_for_se3_raises():
    model = floating_base_model(1)
    config = at.Configuration(model)
    config[1] = leaf((2, 7), 5)   # should be an SE3, not a plain tensor
    config[2] = leaf((2, 1), 6)
    with pytest.raises(TypeError, match="expected SE3"):
        config.assemble()


def manifold_joint_model():
    model = arti.Model()
    base = model.add_free_floating_base(
        "base", arti.Inertia(2.0, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
    inertia = arti.Inertia(0.5, np.array([0.05, 0, 0]), np.eye(3) * 0.01)
    model.add_body("ball", base, arti.Joint.so3(), np.eye(4), inertia)
    model.add_body("planar", base, arti.Joint.se2(), np.eye(4), inertia)
    model.add_body("hinge", base, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), np.eye(4), inertia)
    return model


@pytest.mark.parametrize("wrong_body,wrapper_name", [(2, "SO3"), (3, "SE2")])
def test_configuration_wrong_type_for_manifold_joint_raises(wrong_body, wrapper_name):
    model = manifold_joint_model()
    config = at.Configuration(model)
    config[1] = at.SE3.exp(leaf((2, 6), 7))
    config[2] = at.SO3.exp(leaf((2, 3), 8))
    config[3] = at.SE2.exp(leaf((2, 3), 9))
    config[4] = leaf((2, 1), 10)
    config[wrong_body] = leaf((2, 3), 11)   # overwrite with a plain tensor: wrong type
    with pytest.raises(TypeError, match=f"expected {wrapper_name}"):
        config.assemble()


def test_configuration_assembles_so3_and_se2_blocks():
    model = manifold_joint_model()
    config = at.Configuration(model)
    config[1] = at.SE3.exp(leaf((2, 6), 11))
    config[2] = at.SO3.exp(leaf((2, 3), 12))
    config[3] = at.SE2.exp(leaf((2, 3), 13))
    config[4] = leaf((2, 1), 14)
    value, carrier = config.assemble()
    assert value.shape == (2, model.nq) and carrier.shape == (2, model.nv)


# ---- aba / rnea / mass_matvec / inverse_mass_matvec --------------------------------------------


def test_aba_rnea_match_batch_module_on_floating_base():
    model = floating_base_model(2)
    n = 5
    xi, a0, a1 = leaf((n, 6), 10), leaf((n, 1), 11), leaf((n, 1), 12)
    v = leaf((n, model.nv), 13)
    tau = leaf((n, model.nv), 14)

    config = build_config(model, xi, [a0, a1])
    acceleration = at.aba(model, config, v, tau)

    q_native = config.assemble()[0].detach().numpy()
    v_native = v.detach().numpy()
    tau_native = tau.detach().numpy()
    workspace = arti.batch.BatchWorkspace(model, n)
    expected_a = arti.batch.aba(workspace, q_native, v_native, tau_native)
    np.testing.assert_allclose(acceleration.detach().numpy(), expected_a, atol=1e-9)

    torque = at.rnea(model, build_config(model, xi, [a0, a1]), v, tau)
    expected_tau = arti.batch.rnea(workspace, q_native, v_native, tau_native)
    np.testing.assert_allclose(torque.detach().numpy(), expected_tau, atol=1e-9)


def test_backward_only_returns_the_needed_gradients():
    model = floating_base_model(2)
    n = 5
    xi, a0, a1 = leaf((n, 6), 10), leaf((n, 1), 11), leaf((n, 1), 12)
    v = leaf((n, model.nv), 13)
    tau = leaf((n, model.nv), 14).detach()
    config = build_config(model, xi, [a0, a1])
    at.aba(model, config, v, tau).sum().backward()
    assert v.grad is not None and xi.grad is not None and tau.grad is None

    v = leaf((n, model.nv), 13).detach()
    tau = leaf((n, model.nv), 14)
    fixed = build_config(model, xi.detach(), [a0.detach(), a1.detach()])
    at.aba(model, fixed, v, tau).sum().backward()
    assert tau.grad is not None and v.grad is None


def test_backward_notices_inputs_changed_in_place():
    # The backward pass reads the input tensors themselves, not copies of them.
    model = floating_base_model(2)
    n = 5
    xi, a0, a1 = leaf((n, 6), 10), leaf((n, 1), 11), leaf((n, 1), 12)
    v = leaf((n, model.nv), 13)
    tau = leaf((n, model.nv), 14)
    out = at.aba(model, build_config(model, xi, [a0, a1]), v, tau).sum()
    with torch.no_grad():
        v += 1.0
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        out.backward()


@pytest.mark.parametrize("threads", [1, 3])
def test_non_contiguous_tensors(threads):
    model = floating_base_model(2)
    n = 5
    xi, a0, a1 = leaf((n, 6), 10), leaf((n, 1), 11), leaf((n, 1), 12)
    v = leaf((n, model.nv), 13)
    tau = leaf((n, model.nv), 14)
    stride = lambda x: torch.stack((x, x), 1).reshape(2 * n, -1)[::2]  # noqa: E731
    plain = at.aba(model, build_config(model, xi, [a0, a1]), v, tau, threads=threads)
    strided = at.aba(model, build_config(model, xi, [a0, a1]), stride(v), stride(tau), threads=threads)
    np.testing.assert_array_equal(plain.detach().numpy(), strided.detach().numpy())


def mimic_chain_model():
    model = fixed_base_model(2)
    inertia = arti.Inertia(0.5, np.array([0.03, 0, 0]), np.eye(3) * 0.01)
    placement = np.eye(4)
    placement[:3, 3] = [0.0, 0.1, 0.1]
    model.add_mimic_body("follower", model.num_bodies - 1, arti.Joint.revolute(np.array([0.0, 1.0, 0.0])),
                         placement, 1, 0.5, 0.1, inertia)
    return model


needs_cuda = pytest.mark.skipif(
    arti.cuda is None or not arti.cuda.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")


@pytest.mark.parametrize("device", ["cpu1", "cpu3", pytest.param("cuda:0", marks=needs_cuda)])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("kind", ["fixed", "floating", "mimic"])
@pytest.mark.parametrize("op", ["aba", "rnea", "inverse_mass_matvec", "centroidal_momentum"])
def test_backward_reuses_the_forward_state(op, kind, dtype, device, monkeypatch):
    # The backwards of these ops start from what their forwards kept (no second forward):
    # their gradients are those of the path that runs the op again, also after another call
    # reused the workspace in between. cpuN: the CPU on N threads.
    model = {"fixed": fixed_base_model, "floating": floating_base_model,
             "mimic": mimic_chain_model}[kind]()
    if dtype == torch.float32:
        model = model.to_float32()
    options = {"threads": int(device[3:])} if device.startswith("cpu") else {}
    device = "cpu" if device.startswith("cpu") else device
    n = 9
    joints = model.nv - 6 if kind == "floating" else model.nv

    def gradients(keep):
        monkeypatch.setattr(at, "_KEEP_FORWARD_STATE", keep)
        inputs = [leaf((n, 6), 1)] if kind == "floating" else []
        inputs += [leaf((n, 1), 2 + i) for i in range(joints)]
        v, tau = leaf((n, model.nv), 20), leaf((n, model.nv), 21)
        inputs = [x.detach().to(dtype=dtype, device=device).requires_grad_()
                  for x in inputs + [v, tau]]
        *q_parts, v, tau = inputs
        if kind == "floating":
            q = build_config(model, q_parts[0], q_parts[1:])
        else:
            q = torch.cat(q_parts, dim=1)
        if op in ("inverse_mass_matvec", "centroidal_momentum"):
            call = lambda q, v, tau: getattr(at, op)(model, q, v, **options)  # noqa: E731
        else:
            call = lambda q, v, tau: getattr(at, op)(model, q, v, tau, **options)  # noqa: E731
        a = call(q, v, tau)
        call(q, v.detach() + 1, tau.detach() * 2)  # same workspace
        bar = leaf(tuple(a.shape), 22).detach().to(dtype=dtype, device=device)
        (a * bar).sum().backward()
        return [a.detach()] + [x.grad for x in inputs]

    # rnea keeps nothing on the CPU: there its kept state costs more than it saves.
    kept = {("aba", False): (at._batch, "_aba_vjp_from_factors"),
            ("aba", True): (at._cuda, "_aba_vjp_from_factors_cuda"),
            ("rnea", True): (at._cuda, "_rnea_vjp_from_state_cuda"),
            ("inverse_mass_matvec", False): (at._batch, "_inverse_mass_matvec_vjp_from_factors"),
            ("inverse_mass_matvec", True): (at._cuda, "_inverse_mass_matvec_vjp_from_factors_cuda"),
            ("centroidal_momentum", False): (at._batch, "_centroidal_momentum_vjp_from_center"),
            ("centroidal_momentum", True): (at._cuda, "_centroidal_momentum_vjp_from_center_cuda"),
            }.get((op, device != "cpu"))
    if kept is None:
        pytest.skip(f"{op} keeps no state on {device}")
    calls = []
    module, name = kept
    native = getattr(module, name)
    monkeypatch.setattr(module, name,
                        lambda *args, **kwargs: calls.append(1) or native(*args, **kwargs))
    expected = gradients(False)
    assert not calls
    actual = gradients(True)
    assert calls
    tolerance = 1e-4 if dtype == torch.float32 else 1e-10
    for value, reference in zip(actual, expected):
        assert (value is None) == (reference is None)
        if value is not None:
            np.testing.assert_allclose(value.cpu().numpy(), reference.cpu().numpy(),
                                       atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("seed", [1, 2])
def test_gradcheck_aba_floating_base(seed):
    model = floating_base_model(2)
    n = 3

    def f(xi, a0, a1, v, tau):
        return at.aba(model, build_config(model, xi, [a0, a1]), v, tau)

    args = (leaf((n, 6), seed), leaf((n, 1), seed + 10), leaf((n, 1), seed + 20),
            leaf((n, model.nv), seed + 30), leaf((n, model.nv), seed + 40))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_gradcheck_rnea_floating_base():
    model = floating_base_model(2)
    n = 3

    def f(xi, a0, a1, v, a):
        return at.rnea(model, build_config(model, xi, [a0, a1]), v, a)

    args = (leaf((n, 6), 50), leaf((n, 1), 51), leaf((n, 1), 52), leaf((n, model.nv), 53),
            leaf((n, model.nv), 54))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_gradcheck_mass_matvec_and_inverse_floating_base():
    model = floating_base_model(2)
    n = 3

    def mass(xi, a0, a1, x):
        return at.mass_matvec(model, build_config(model, xi, [a0, a1]), x)

    def inverse_mass(xi, a0, a1, x):
        return at.inverse_mass_matvec(model, build_config(model, xi, [a0, a1]), x)

    args = (leaf((n, 6), 60), leaf((n, 1), 61), leaf((n, 1), 62), leaf((n, model.nv), 63))
    assert torch.autograd.gradcheck(mass, args, eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(inverse_mass, args, eps=1e-6, atol=1e-4)


def test_plain_tensor_q_for_models_without_manifold_joints():
    model = fixed_base_model(3)
    n = 4

    def f(q, v, tau):
        return at.aba(model, q, v, tau)

    args = (leaf((n, model.nv), 70), leaf((n, model.nv), 71), leaf((n, model.nv), 72))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_plain_tensor_rejected_for_manifold_models():
    model = floating_base_model(1)
    n = 2
    q_plain = leaf((n, model.nv), 80)   # wrong shape too (nv != nq), but the kind check fires first
    v = leaf((n, model.nv), 81)
    tau = leaf((n, model.nv), 82)
    with pytest.raises(TypeError, match="Configuration"):
        at.aba(model, q_plain, v, tau)


def test_gradcheck_aba_with_se3_so3_se2_and_revolute_joints():
    model = manifold_joint_model()
    n = 3

    def f(xi_base, xi_ball, xi_planar, angle, v, tau):
        config = at.Configuration(model)
        config[1] = at.SE3.exp(xi_base)
        config[2] = at.SO3.exp(xi_ball)
        config[3] = at.SE2.exp(xi_planar)
        config[4] = angle
        return at.aba(model, config, v, tau)

    args = (leaf((n, 6), 90), leaf((n, 3), 91), leaf((n, 3), 92), leaf((n, 1), 93),
            leaf((n, model.nv), 94), leaf((n, model.nv), 95))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_gradcheck_rnea_with_se3_so3_se2_and_revolute_joints():
    model = manifold_joint_model()
    n = 3

    def f(xi_base, xi_ball, xi_planar, angle, v, a):
        config = at.Configuration(model)
        config[1] = at.SE3.exp(xi_base)
        config[2] = at.SO3.exp(xi_ball)
        config[3] = at.SE2.exp(xi_planar)
        config[4] = angle
        return at.rnea(model, config, v, a)

    args = (leaf((n, 6), 100), leaf((n, 3), 101), leaf((n, 3), 102), leaf((n, 1), 103),
            leaf((n, model.nv), 104), leaf((n, model.nv), 105))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_gradcheck_mass_matvec_and_inverse_with_se3_so3_se2_and_revolute_joints():
    model = manifold_joint_model()
    n = 3

    def mass(xi_base, xi_ball, xi_planar, angle, x):
        config = at.Configuration(model)
        config[1] = at.SE3.exp(xi_base)
        config[2] = at.SO3.exp(xi_ball)
        config[3] = at.SE2.exp(xi_planar)
        config[4] = angle
        return at.mass_matvec(model, config, x)

    def inverse_mass(xi_base, xi_ball, xi_planar, angle, x):
        config = at.Configuration(model)
        config[1] = at.SE3.exp(xi_base)
        config[2] = at.SO3.exp(xi_ball)
        config[3] = at.SE2.exp(xi_planar)
        config[4] = angle
        return at.inverse_mass_matvec(model, config, x)

    args = (leaf((n, 6), 110), leaf((n, 3), 111), leaf((n, 3), 112), leaf((n, 1), 113),
            leaf((n, model.nv), 114))
    assert torch.autograd.gradcheck(mass, args, eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(inverse_mass, args, eps=1e-6, atol=1e-4)


@pytest.mark.parametrize("snippet", [
    "a = at.aba(model, q, v, tau)",
    "a = at.aba(model, q, v, tau); a.sum().backward()",
    "ws = at.make_workspace(model, 4); a = at.aba(model, q, v, tau, workspace=ws)",
    "ws = at.make_workspace(model, 4); a = at.aba(model, q, v, tau, workspace=ws); del ws",
    "a = at.rnea(model, q, v, tau); b = at.mass_matvec(model, q, a)",
], ids=["forward", "backward", "workspace", "dropped_workspace", "chained"])
def test_a_result_alive_at_exit_reports_no_leaks(snippet):
    source = f"""
import numpy as np, torch, articulus as arti, articulus.torch as at
model = arti.Model()
model.add_root()
inertia = arti.Inertia(1.0, np.zeros(3), np.eye(3))
model.add_body("link", 0, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), np.eye(4), inertia)
q = torch.zeros(4, 1, dtype=torch.float64, requires_grad=True)
v = torch.zeros(4, 1, dtype=torch.float64)
tau = torch.ones(4, 1, dtype=torch.float64)
{snippet}
"""
    result = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "leaked" not in result.stderr


def test_an_in_place_transpose_is_seen():
    """A CPU tensor's NumPy view is kept on it between calls; an in-place transpose of a square
    tensor keeps its data pointer and shape, so the view must not be reused."""
    model = fixed_base_model(3)
    n = model.nv
    rng = np.random.default_rng(4)
    q, v, a = (torch.tensor(rng.uniform(-1, 1, (n, n))) for _ in range(3))
    at.rnea(model, q, v, a)          # keeps the views
    v.t_()
    torch.testing.assert_close(at.rnea(model, q, v, a), at.rnea(model, q, v.contiguous(), a))
