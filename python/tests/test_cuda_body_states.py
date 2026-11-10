"""forward_kinematics_cuda, forward_velocities_cuda and forward_accelerations_cuda: the body poses
and motions as CUDA tensors, the same values as the host downloads in every reference frame."""
import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")

cu = arti.cuda
pytestmark = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")

ROBOTS = 24
R = arti.ReferenceFrame
REFERENCES = (R.LOCAL, R.LOCAL_WORLD_ALIGNED, R.WORLD)
ASSETS = __import__("pathlib").Path(__file__).resolve().parents[2] / "assets" / "urdf"


def batches(model, precision):
    float32 = precision == "float"
    if float32:
        model = model.to_float32()
    numpy_dtype, torch_dtype = (np.float32, torch.float32) if float32 else (np.float64, torch.float64)
    rng = np.random.default_rng(0)
    q = np.stack([np.asarray(arti.random_configuration(model, seed=i)) for i in range(ROBOTS)])
    v, a = rng.uniform(-1, 1, (2, ROBOTS, model.nv))
    q, v, a = (x.astype(numpy_dtype) for x in (q, v, a))
    device_model, batch_type = ((cu.DeviceModel32, cu.Batch32) if float32
                                else (cu.DeviceModel, cu.Batch))
    host = batch_type(device_model(model), model, ROBOTS)
    host.upload(q=q.T.copy(), v=v.T.copy(), a=a.T.copy())
    device = batch_type(device_model(model), model, ROBOTS)
    tensor = lambda x: torch.tensor(x, dtype=torch_dtype, device="cuda")
    device.upload_cuda(q=tensor(q), v=tensor(v), a=tensor(a))
    return model, host, device


@pytest.fixture(params=["g1", "go2"])
def model(request):
    path = ASSETS / {"g1": "g1/g1_23dof.urdf", "go2": "go2/go2.urdf"}[request.param]
    if not path.exists() or not arti.has_urdf:
        pytest.skip("the URDF assets or the URDF loader are not available")
    return arti.load_urdf(str(path), free_floating_base=True)


@pytest.mark.parametrize("precision", ["double", "float"])
def test_body_poses_match_the_host(model, precision):
    model, host, device = batches(model, precision)
    bodies = model.num_bodies
    poses = cu.forward_kinematics_cuda(device)
    assert poses.is_cuda and poses.shape == (ROBOTS, bodies * 12)
    expected = np.moveaxis(np.asarray(cu.forward_kinematics(host)), -1, 0)     # (batch, bodies, 4, 4)
    got = poses.reshape(ROBOTS, bodies, 12).cpu().numpy()
    np.testing.assert_array_equal(got[:, :, :9].reshape(ROBOTS, bodies, 3, 3), expected[:, :, :3, :3])
    np.testing.assert_array_equal(got[:, :, 9:], expected[:, :, :3, 3])


@pytest.mark.parametrize("precision", ["double", "float"])
@pytest.mark.parametrize("reference", REFERENCES, ids=[r.name for r in REFERENCES])
def test_body_motions_match_the_host(model, precision, reference):
    model, host, device = batches(model, precision)
    bodies = model.num_bodies
    for name in ("forward_velocities", "forward_accelerations"):
        got = getattr(cu, name + "_cuda")(device, reference)
        assert got.is_cuda and got.shape == (ROBOTS, bodies * 6)
        expected = np.moveaxis(np.asarray(getattr(cu, name)(host, reference)), -1, 0)   # (batch, bodies, 6)
        # The host expresses the motions on the host, the device on the device: the same formula,
        # so equal to rounding.
        tolerance = 1e-5 if precision == "float" else 1e-12
        np.testing.assert_allclose(got.reshape(ROBOTS, bodies, 6).cpu().numpy(), expected,
                                   rtol=tolerance, atol=tolerance)


def test_body_states_write_into_out(model):
    model, _, device = batches(model, "double")
    bodies = model.num_bodies
    poses = torch.full((ROBOTS, bodies, 12), float("nan"), dtype=torch.float64, device="cuda")
    velocities = torch.full((ROBOTS, bodies * 6), float("nan"), dtype=torch.float64, device="cuda")
    assert cu.forward_kinematics_cuda(device, out=poses) is poses
    assert cu.forward_velocities_cuda(device, R.WORLD, out=velocities) is velocities
    assert torch.equal(poses.reshape(ROBOTS, -1), cu.forward_kinematics_cuda(device))
    assert torch.equal(velocities, cu.forward_velocities_cuda(device, R.WORLD))
