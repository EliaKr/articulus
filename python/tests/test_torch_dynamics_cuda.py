import subprocess
import sys

import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

cu = arti.cuda
pytestmark = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")

# "No host round trip" is a property of the implementation (every value stays device-resident,
# verifiable by code review or an nsys trace of python/src/cuda.cpp's "_cuda"-suffixed bindings),
# not something a unit test can assert directly -- what these tests check is correctness: the
# CUDA path agrees with the CPU path, its gradient is right, and it is correctly ordered against
# a caller's own CUDA stream.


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


def floating_base_model(leg_count=0):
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


def build_config_cpu(model, xi, angles):
    config = at.Configuration(model)
    config[1] = at.SE3.exp(xi)
    for i, angle in enumerate(angles):
        config[2 + i] = angle
    return config


def leaf_cuda(shape, seed):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(-1, 1, shape), dtype=torch.float64, device="cuda",
                        requires_grad=True)


def leaf_cpu(shape, seed):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(-1, 1, shape), dtype=torch.float64)


# ---- parity with the CPU path -------------------------------------------------------------------


def test_aba_cuda_matches_cpu():
    model = fixed_base_model()
    n = 6
    q, v, tau = leaf_cpu((n, model.nv), 1), leaf_cpu((n, model.nv), 2), leaf_cpu((n, model.nv), 3)
    a_cpu = at.aba(model, q, v, tau)
    a_cuda = at.aba(model, q.cuda(), v.cuda(), tau.cuda())
    assert a_cuda.is_cuda
    np.testing.assert_allclose(a_cuda.cpu().numpy(), a_cpu.numpy(), atol=1e-9)


def test_rnea_cuda_matches_cpu():
    model = fixed_base_model()
    n = 6
    q, v, a = leaf_cpu((n, model.nv), 4), leaf_cpu((n, model.nv), 5), leaf_cpu((n, model.nv), 6)
    tau_cpu = at.rnea(model, q, v, a)
    tau_cuda = at.rnea(model, q.cuda(), v.cuda(), a.cuda())
    assert tau_cuda.is_cuda
    np.testing.assert_allclose(tau_cuda.cpu().numpy(), tau_cpu.numpy(), atol=1e-9)


def test_mass_matvec_cuda_matches_cpu():
    model = fixed_base_model()
    n = 6
    q, x = leaf_cpu((n, model.nv), 7), leaf_cpu((n, model.nv), 8)
    y_cpu = at.mass_matvec(model, q, x)
    y_cuda = at.mass_matvec(model, q.cuda(), x.cuda())
    assert y_cuda.is_cuda
    np.testing.assert_allclose(y_cuda.cpu().numpy(), y_cpu.numpy(), atol=1e-9)


def test_inverse_mass_matvec_cuda_matches_cpu():
    model = fixed_base_model()
    n = 6
    q, x = leaf_cpu((n, model.nv), 9), leaf_cpu((n, model.nv), 10)
    z_cpu = at.inverse_mass_matvec(model, q, x)
    z_cuda = at.inverse_mass_matvec(model, q.cuda(), x.cuda())
    assert z_cuda.is_cuda
    np.testing.assert_allclose(z_cuda.cpu().numpy(), z_cpu.numpy(), atol=1e-9)


# ---- gradcheck: loss.backward() matches a finite difference, on CUDA tensors -------------------


def test_gradcheck_aba_cuda():
    model = fixed_base_model()
    n = 3
    args = (leaf_cuda((n, model.nv), 11), leaf_cuda((n, model.nv), 12), leaf_cuda((n, model.nv), 13))
    assert torch.autograd.gradcheck(lambda q, v, tau: at.aba(model, q, v, tau), args,
                                    eps=1e-6, atol=1e-4)


def test_gradcheck_rnea_cuda():
    model = fixed_base_model()
    n = 3
    args = (leaf_cuda((n, model.nv), 14), leaf_cuda((n, model.nv), 15), leaf_cuda((n, model.nv), 16))
    assert torch.autograd.gradcheck(lambda q, v, a: at.rnea(model, q, v, a), args,
                                    eps=1e-6, atol=1e-4)


def test_gradcheck_mass_matvec_cuda():
    model = fixed_base_model()
    n = 3
    args = (leaf_cuda((n, model.nv), 17), leaf_cuda((n, model.nv), 18))
    assert torch.autograd.gradcheck(lambda q, x: at.mass_matvec(model, q, x), args,
                                    eps=1e-6, atol=1e-4)


def test_gradcheck_inverse_mass_matvec_cuda():
    model = fixed_base_model()
    n = 3
    args = (leaf_cuda((n, model.nv), 19), leaf_cuda((n, model.nv), 20))
    assert torch.autograd.gradcheck(lambda q, x: at.inverse_mass_matvec(model, q, x), args,
                                    eps=1e-6, atol=1e-4)


# ---- stream correctness: a fresh, non-default stream, never synchronized explicitly ------------


def test_aba_cuda_on_a_non_default_stream():
    """The whole point of threading a stream through: as long as every consumer (including this
    test's own .cpu() read) stays on the same stream the producer used, no explicit synchronize()
    is needed -- stream order alone is enough. Crossing streams without synchronizing is a
    separate, well-known CUDA hazard this is not testing."""
    model = fixed_base_model()
    n = 9
    q, v, tau = leaf_cpu((n, model.nv), 21), leaf_cpu((n, model.nv), 22), leaf_cpu((n, model.nv), 23)
    expected = at.aba(model, q, v, tau).numpy()

    side_stream = torch.cuda.Stream()
    with torch.cuda.stream(side_stream):
        got = at.aba(model, q.cuda(), v.cuda(), tau.cuda()).cpu().numpy()
    np.testing.assert_allclose(got, expected, atol=1e-9)


# ---- dispatch / error behavior ------------------------------------------------------------------


def test_aba_cuda_raises_for_a_manifold_model():
    model = floating_base_model()
    n = 2
    q = torch.zeros(n, model.nv, device="cuda", dtype=torch.float64)
    v = torch.zeros(n, model.nv, device="cuda", dtype=torch.float64)
    tau = torch.zeros(n, model.nv, device="cuda", dtype=torch.float64)
    with pytest.raises(TypeError, match="Configuration"):
        at.aba(model, q, v, tau)


def test_aba_cuda_rejects_a_cpu_companion_tensor():
    """Every argument must be on one device -- a stray CPU tensor (e.g. `v` never moved to the
    GPU) is rejected rather than silently copied."""
    model = fixed_base_model()
    n = 2
    q = torch.zeros(n, model.nv, device="cuda", dtype=torch.float64)
    v = torch.zeros(n, model.nv, dtype=torch.float64)   # CPU, not CUDA
    tau = torch.zeros(n, model.nv, device="cuda", dtype=torch.float64)
    with pytest.raises(ValueError, match="one device"):
        at.aba(model, q, v, tau)


# ---- a CPU-built Configuration moved with Configuration.to("cuda"): the dynamics run on CUDA and
# ---- the gradient reaches the CPU leaves (xi and the joint angles) through the explicit move.


def test_aba_cuda_configuration_matches_cpu():
    model = floating_base_model(2)
    n = 5
    xi, a0, a1 = leaf_cpu((n, 6), 40), leaf_cpu((n, 1), 41), leaf_cpu((n, 1), 42)
    v, tau = leaf_cpu((n, model.nv), 43), leaf_cpu((n, model.nv), 44)

    a_cpu = at.aba(model, build_config_cpu(model, xi, [a0, a1]), v, tau)
    a_cuda = at.aba(model, build_config_cpu(model, xi, [a0, a1]).to("cuda"), v.cuda(), tau.cuda())
    assert a_cuda.is_cuda
    np.testing.assert_allclose(a_cuda.detach().cpu().numpy(), a_cpu.detach().numpy(), atol=1e-9)


def test_gradcheck_aba_cuda_configuration():
    model = floating_base_model(2)
    n = 3

    def f(xi, a0, a1, v, tau):
        config = build_config_cpu(model, xi, [a0, a1]).to("cuda")
        return at.aba(model, config, v, tau)

    args = (leaf_cpu((n, 6), 45), leaf_cpu((n, 1), 46), leaf_cpu((n, 1), 47),
            leaf_cuda((n, model.nv), 48), leaf_cuda((n, model.nv), 49))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_aba_configuration_with_cpu_companions_stays_on_cpu():
    model = floating_base_model(2)
    n = 4
    xi, a0, a1 = leaf_cpu((n, 6), 50), leaf_cpu((n, 1), 51), leaf_cpu((n, 1), 52)
    v, tau = leaf_cpu((n, model.nv), 53), leaf_cpu((n, model.nv), 54)
    a = at.aba(model, build_config_cpu(model, xi, [a0, a1]), v, tau)
    assert not a.is_cuda


def test_rnea_cuda_configuration_matches_cpu():
    model = floating_base_model(2)
    n = 5
    xi, a0, a1 = leaf_cpu((n, 6), 55), leaf_cpu((n, 1), 56), leaf_cpu((n, 1), 57)
    v, a = leaf_cpu((n, model.nv), 58), leaf_cpu((n, model.nv), 59)

    tau_cpu = at.rnea(model, build_config_cpu(model, xi, [a0, a1]), v, a)
    tau_cuda = at.rnea(model, build_config_cpu(model, xi, [a0, a1]).to("cuda"), v.cuda(), a.cuda())
    assert tau_cuda.is_cuda
    np.testing.assert_allclose(tau_cuda.detach().cpu().numpy(), tau_cpu.detach().numpy(), atol=1e-9)


def test_gradcheck_rnea_cuda_configuration():
    model = floating_base_model(2)
    n = 3

    def f(xi, a0, a1, v, a):
        config = build_config_cpu(model, xi, [a0, a1]).to("cuda")
        return at.rnea(model, config, v, a)

    args = (leaf_cpu((n, 6), 60), leaf_cpu((n, 1), 61), leaf_cpu((n, 1), 62),
            leaf_cuda((n, model.nv), 63), leaf_cuda((n, model.nv), 64))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_mass_matvec_cuda_configuration_matches_cpu():
    model = floating_base_model(2)
    n = 5
    xi, a0, a1 = leaf_cpu((n, 6), 65), leaf_cpu((n, 1), 66), leaf_cpu((n, 1), 67)
    x = leaf_cpu((n, model.nv), 68)

    y_cpu = at.mass_matvec(model, build_config_cpu(model, xi, [a0, a1]), x)
    y_cuda = at.mass_matvec(model, build_config_cpu(model, xi, [a0, a1]).to("cuda"), x.cuda())
    assert y_cuda.is_cuda
    np.testing.assert_allclose(y_cuda.detach().cpu().numpy(), y_cpu.detach().numpy(), atol=1e-9)


def test_gradcheck_mass_matvec_cuda_configuration():
    model = floating_base_model(2)
    n = 3

    def f(xi, a0, a1, x):
        config = build_config_cpu(model, xi, [a0, a1]).to("cuda")
        return at.mass_matvec(model, config, x)

    args = (leaf_cpu((n, 6), 69), leaf_cpu((n, 1), 70), leaf_cpu((n, 1), 71),
            leaf_cuda((n, model.nv), 72))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_inverse_mass_matvec_cuda_configuration_matches_cpu():
    model = floating_base_model(2)
    n = 5
    xi, a0, a1 = leaf_cpu((n, 6), 73), leaf_cpu((n, 1), 74), leaf_cpu((n, 1), 75)
    x = leaf_cpu((n, model.nv), 76)

    z_cpu = at.inverse_mass_matvec(model, build_config_cpu(model, xi, [a0, a1]), x)
    z_cuda = at.inverse_mass_matvec(model, build_config_cpu(model, xi, [a0, a1]).to("cuda"), x.cuda())
    assert z_cuda.is_cuda
    np.testing.assert_allclose(z_cuda.detach().cpu().numpy(), z_cpu.detach().numpy(), atol=1e-9)


def test_gradcheck_inverse_mass_matvec_cuda_configuration():
    model = floating_base_model(2)
    n = 3

    def f(xi, a0, a1, x):
        config = build_config_cpu(model, xi, [a0, a1]).to("cuda")
        return at.inverse_mass_matvec(model, config, x)

    args = (leaf_cpu((n, 6), 77), leaf_cpu((n, 1), 78), leaf_cpu((n, 1), 79),
            leaf_cuda((n, model.nv), 80))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


# ---- a Configuration built from CUDA tensors and CUDA-built SE3 blocks: assemble() itself is
# ---- CUDA. `build_config_cpu` is reused with CUDA xi/angles -- it wraps whatever device it is given.


def test_aba_cuda_all_cuda_configuration_matches_cpu():
    model = floating_base_model(2)
    n = 5
    xi, a0, a1 = leaf_cpu((n, 6), 81), leaf_cpu((n, 1), 82), leaf_cpu((n, 1), 83)
    v, tau = leaf_cpu((n, model.nv), 84), leaf_cpu((n, model.nv), 85)

    a_cpu = at.aba(model, build_config_cpu(model, xi, [a0, a1]), v, tau)

    xi_cuda, a0_cuda, a1_cuda = xi.detach().cuda(), a0.detach().cuda(), a1.detach().cuda()
    config_cuda = build_config_cpu(model, xi_cuda, [a0_cuda, a1_cuda])
    value, carrier = config_cuda.assemble()
    assert value.is_cuda and carrier.is_cuda   # the new capability: assemble() itself is CUDA
    a_cuda = at.aba(model, config_cuda, v.cuda(), tau.cuda())
    assert a_cuda.is_cuda
    np.testing.assert_allclose(a_cuda.detach().cpu().numpy(), a_cpu.detach().numpy(), atol=1e-9)


def test_gradcheck_aba_all_cuda_configuration():
    """The bug this fixes: backward used to unconditionally .cpu() the dynamics' own q_bar,
    which PyTorch's autograd engine rejects outright once q_carrier is already CUDA (a
    mismatched-device gradient). xi/a0/a1 are CUDA leaves here -- unlike the mixed-device
    gradcheck tests above, which keep them on CPU -- so this exercises exactly that path."""
    model = floating_base_model(2)
    n = 3

    def f(xi, a0, a1, v, tau):
        config = build_config_cpu(model, xi, [a0, a1])
        return at.aba(model, config, v, tau)

    args = (leaf_cuda((n, 6), 86), leaf_cuda((n, 1), 87), leaf_cuda((n, 1), 88),
            leaf_cuda((n, model.nv), 89), leaf_cuda((n, model.nv), 90))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_gradcheck_rnea_all_cuda_configuration():
    model = floating_base_model(2)
    n = 3

    def f(xi, a0, a1, v, a):
        config = build_config_cpu(model, xi, [a0, a1])
        return at.rnea(model, config, v, a)

    args = (leaf_cuda((n, 6), 91), leaf_cuda((n, 1), 92), leaf_cuda((n, 1), 93),
            leaf_cuda((n, model.nv), 94), leaf_cuda((n, model.nv), 95))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_gradcheck_mass_matvec_all_cuda_configuration():
    model = floating_base_model(2)
    n = 3

    def f(xi, a0, a1, x):
        config = build_config_cpu(model, xi, [a0, a1])
        return at.mass_matvec(model, config, x)

    args = (leaf_cuda((n, 6), 96), leaf_cuda((n, 1), 97), leaf_cuda((n, 1), 98),
            leaf_cuda((n, model.nv), 99))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_gradcheck_inverse_mass_matvec_all_cuda_configuration():
    model = floating_base_model(2)
    n = 3

    def f(xi, a0, a1, x):
        config = build_config_cpu(model, xi, [a0, a1])
        return at.inverse_mass_matvec(model, config, x)

    args = (leaf_cuda((n, 6), 100), leaf_cuda((n, 1), 101), leaf_cuda((n, 1), 102),
            leaf_cuda((n, model.nv), 103))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_a_cuda_result_alive_at_exit_reports_no_leaks():
    source = """
import numpy as np, torch, articulus as arti, articulus.torch as at
model = arti.Model()
model.add_root()
inertia = arti.Inertia(1.0, np.zeros(3), np.eye(3))
model.add_body("link", 0, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), np.eye(4), inertia)
q = torch.zeros(4, 1, dtype=torch.float64, device="cuda", requires_grad=True)
v = torch.zeros(4, 1, dtype=torch.float64, device="cuda")
tau = torch.ones(4, 1, dtype=torch.float64, device="cuda")
a = at.aba(model, q, v, tau)
a.sum().backward()
"""
    result = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "leaked" not in result.stderr


def test_a_cpu_configuration_with_cuda_tensors_is_refused():
    """A Configuration of CPU blocks next to CUDA v/tau, or with blocks on both devices, is an
    error: nothing is copied between the CPU and CUDA implicitly."""
    model = floating_base_model(2)
    n = 2
    xi, a0, a1 = leaf_cpu((n, 6), 90), leaf_cpu((n, 1), 91), leaf_cpu((n, 1), 92)
    v, tau = leaf_cuda((n, model.nv), 93), leaf_cuda((n, model.nv), 94)
    with pytest.raises(ValueError, match="one device"):
        at.aba(model, build_config_cpu(model, xi, [a0, a1]), v, tau)
    with pytest.raises(ValueError, match="one device"):
        build_config_cpu(model, xi, [a0.cuda(), a1]).assemble()
    with pytest.raises(ValueError, match="one device"):
        at.Configuration.from_blocks(model, at.SE3.exp(xi), torch.cat([a0, a1], dim=-1).cuda())
    with pytest.raises(ValueError, match="one device"):
        at.SE3.exp(xi) @ at.SE3.exp(xi.detach().cuda())


def test_configuration_and_poses_move_with_to():
    model = floating_base_model(2)
    xi, a0, a1 = leaf_cpu((3, 6), 95), leaf_cpu((3, 1), 96), leaf_cpu((3, 1), 97)
    config = build_config_cpu(model, xi, [a0, a1])
    assert config.device == torch.device("cpu")
    moved = config.to("cuda")
    assert moved.device.type == "cuda" and moved.to("cpu").device == torch.device("cpu")
    xi.requires_grad_(True)
    pose = at.SE3.exp(xi)
    assert pose.to("cuda").device.type == "cuda" and pose.to(torch.float32).value.dtype == torch.float32
    at.log6(pose.to("cuda")).sum().backward()
    assert xi.grad is not None and xi.grad.device == torch.device("cpu")
