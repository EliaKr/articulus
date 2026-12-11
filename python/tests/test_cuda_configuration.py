"""Parity tests for CUDA configuration utilities: distance, zero, neutral, random_configuration,
and is_configuration_valid."""
import numpy as np
import pytest

import articulus as arti
from conftest import make_tree

torch = pytest.importorskip("torch")

cu = arti.cuda
pytestmark = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")

ROBOTS = 16


def _make_fixed_model():
    m = arti.Model()
    m.add_root()
    inertia = arti.Inertia(1.0, np.array([0.1, 0.0, 0.0]), np.eye(3))
    m.add_body("b1", 0, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), np.eye(4), inertia)
    m.add_body("b2", 1, arti.Joint.prismatic(np.array([1.0, 0.0, 0.0])), np.eye(4), inertia)
    return m


@pytest.fixture(params=["fixed", "floating_go2", "mixed"])
def model(request, go2_path):
    if request.param == "fixed":
        return _make_fixed_model()
    if request.param == "floating_go2":
        return arti.load_urdf(go2_path, free_floating_base=True)
    return make_tree(seed=7, floating=True, mimic=False, count=6)


@pytest.mark.parametrize("use_float32,atol", [
    (False, 1e-11),
    (True, 1e-5),
])
def test_zero_neutral_distance_random_valid_parity(model, use_float32, atol):
    if use_float32:
        m = model.to_float32()
        dtype = np.float32
        torch_dtype = torch.float32
        dm = cu.DeviceModel32(m)
        b = cu.Batch32(dm, m, ROBOTS)
        ws = arti.batch.BatchWorkspace32(m, ROBOTS)
    else:
        m = model
        dtype = np.float64
        torch_dtype = torch.float64
        dm = cu.DeviceModel(m)
        b = cu.Batch(dm, m, ROBOTS)
        ws = arti.batch.BatchWorkspace(m, ROBOTS)

    # zero_cuda (Batch & DeviceModel & out=)
    z_batch = cu.zero_cuda(b)
    z_model = cu.zero_cuda(dm, ROBOTS)
    z_out = torch.full((ROBOTS, m.nq), 7.0, dtype=torch_dtype, device="cuda")
    z_ret = cu.zero_cuda(b, out=z_out)
    assert z_ret is z_out
    assert z_batch.shape == (ROBOTS, m.nq)
    assert z_batch.dtype == torch_dtype
    expected_zero = np.tile(np.asarray(arti.zero(m), dtype=dtype), (ROBOTS, 1))
    np.testing.assert_allclose(z_batch.cpu().numpy(), expected_zero, atol=0)
    np.testing.assert_allclose(z_model.cpu().numpy(), expected_zero, atol=0)
    np.testing.assert_allclose(z_out.cpu().numpy(), expected_zero, atol=0)

    # neutral_cuda (Batch & DeviceModel & out=)
    n_batch = cu.neutral_cuda(b)
    n_model = cu.neutral_cuda(dm, ROBOTS)
    n_out = torch.empty((ROBOTS, m.nq), dtype=torch_dtype, device="cuda")
    n_ret = cu.neutral_cuda(b, out=n_out)
    assert n_ret is n_out
    expected_neutral = np.tile(np.asarray(arti.neutral(m), dtype=dtype), (ROBOTS, 1))
    np.testing.assert_allclose(n_batch.cpu().numpy(), expected_neutral, atol=atol)
    np.testing.assert_allclose(n_model.cpu().numpy(), expected_neutral, atol=atol)
    np.testing.assert_allclose(n_out.cpu().numpy(), expected_neutral, atol=atol)

    # random_configuration_cuda (deterministic with seed, valid under scalar & CUDA)
    q0 = cu.random_configuration_cuda(b, seed=42, unbounded_range=0.8)
    q0_again = cu.random_configuration_cuda(dm, ROBOTS, seed=42, unbounded_range=0.8)
    q1 = cu.random_configuration_cuda(b, seed=99, unbounded_range=0.8)
    assert q0.shape == (ROBOTS, m.nq)
    assert q0.dtype == torch_dtype
    np.testing.assert_allclose(q0.cpu().numpy(), q0_again.cpu().numpy(), atol=0)

    # is_configuration_valid_cuda (all valid for random configurations)
    valid_q0 = cu.is_configuration_valid_cuda(b, q0)
    valid_q0_dm = cu.is_configuration_valid_cuda(dm, q0)
    assert valid_q0.shape == (ROBOTS,)
    assert valid_q0.dtype == torch.bool
    assert bool(valid_q0.all().item())
    assert bool(valid_q0_dm.all().item())

    # Corrupt row 0 with NaN and verify is_configuration_valid_cuda matches SIMD
    q_bad = q0.clone()
    q_bad[0, 0] = float("nan")
    valid_out = torch.empty((ROBOTS,), dtype=torch.bool, device="cuda")
    valid_ret = cu.is_configuration_valid_cuda(b, q_bad, out=valid_out)
    assert valid_ret is valid_out
    expected_valid = arti.batch.is_configuration_valid(ws, q_bad.cpu().numpy())
    np.testing.assert_array_equal(valid_out.cpu().numpy(), expected_valid)
    assert not bool(valid_out[0].item())
    assert bool(valid_out[1:].all().item())

    # distance_cuda (Batch & DeviceModel & out= & stream=), compared to SIMD distance
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        d_batch = cu.distance_cuda(b, q0, q1, stream=stream.cuda_stream)
    stream.synchronize()
    d_model = cu.distance_cuda(dm, q0, q1)
    d_out = torch.empty((ROBOTS,), dtype=torch_dtype, device="cuda")
    d_ret = cu.distance_cuda(b, q0, q1, out=d_out)
    assert d_ret is d_out
    assert d_batch.shape == (ROBOTS,)
    assert d_batch.dtype == torch_dtype
    expected_dist = arti.batch.distance(ws, q0.cpu().numpy(), q1.cpu().numpy())
    np.testing.assert_allclose(d_batch.cpu().numpy(), expected_dist, rtol=atol, atol=atol)
    np.testing.assert_allclose(d_model.cpu().numpy(), expected_dist, rtol=atol, atol=atol)
    np.testing.assert_allclose(d_out.cpu().numpy(), expected_dist, rtol=atol, atol=atol)
