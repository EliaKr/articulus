"""articulus.cuda's tensor calls keep their inputs' precision: float32 in, float32 out, never a
quiet copy to float64 (the manifold operations take untyped arguments and must still pick the
overload of their inputs' dtype)."""
import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")

cu = arti.cuda
pytestmark = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")

ROBOTS = 16
# value, tangent, point and Gram-Schmidt input sizes of each group
GROUPS = {"se3": (7, 6, 3, 9), "so3": (4, 3, 3, 6), "se2": (3, 3, 2, 4)}
LOG = {"se3": "log6", "so3": "log3", "se2": "log"}
# Every manifold *_cuda call and its arguments: V a group value, D a tangent, P a point, Z a
# Gram-Schmidt input. Every such call in articulus.cuda must be listed here.
OPERATIONS = {
    "compose": "VV", "compose_jvp": "VDD", "compose_vjp": "VD", "inverse": "V", "inverse_jvp": "VD",
    "inverse_vjp": "VD", "act": "VP", "act_jvp": "VPDP", "act_vjp": "VPP", "LOG": "VV",
    "LOG_jvp": "VVDD", "LOG_vjp": "VVD", "adjoint": "VD", "adjoint_transpose": "VD", "exp": "D",
    "exp_jvp": "DD", "exp_vjp": "DD", "gram_schmidt": "Z", "gram_schmidt_jvp": "ZZ",
    "gram_schmidt_vjp": "ZD",
}


def calls():
    for group in GROUPS:
        for operation, arguments in OPERATIONS.items():
            yield f"{group}_{operation.replace('LOG', LOG[group])}_cuda", group, arguments


def arguments(group, kinds, seed=0):
    """float64 arguments: group values from the exponential of small tangents."""
    value, tangent, point, raw = GROUPS[group]
    generator = torch.Generator(device="cuda").manual_seed(seed)
    random = lambda width: 0.5 * torch.randn(ROBOTS, width, dtype=torch.float64, device="cuda",
                                             generator=generator)
    exp = getattr(cu, f"{group}_exp_cuda")
    sizes = {"D": tangent, "P": point, "Z": raw}
    return [exp(random(tangent)) if kind == "V" else random(sizes[kind]) for kind in kinds]


def outputs(result):
    return [result] if torch.is_tensor(result) else [entry for entry in result if entry is not None]


def test_every_manifold_call_is_covered():
    listed = {name for name, _, _ in calls()}
    present = {name for name in dir(cu)
               if name.endswith("_cuda") and name.split("_")[0] in GROUPS}
    assert present == listed, (sorted(present - listed), sorted(listed - present))


@pytest.mark.parametrize("name,group,kinds", list(calls()), ids=[c[0] for c in calls()])
def test_manifold_calls_keep_the_precision(name, group, kinds):
    function = getattr(cu, name)
    reference = arguments(group, kinds)
    expected = outputs(function(*reference))
    assert all(tensor.dtype == torch.float64 for tensor in expected)
    single = outputs(function(*[tensor.float() for tensor in reference]))
    assert len(single) == len(expected)
    for got, want in zip(single, expected):
        assert got.dtype == torch.float32, f"{name} returned {got.dtype} for float32 inputs"
        torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name,group,kinds", [c for c in calls() if len(c[2]) > 1],
                         ids=[c[0] for c in calls() if len(c[2]) > 1])
def test_manifold_calls_reject_mixed_precision(name, group, kinds):
    mixed = arguments(group, kinds)
    mixed[0] = mixed[0].float()
    with pytest.raises(TypeError):
        getattr(cu, name)(*mixed)


def test_batch32_tensor_calls_stay_float32(go2_path):
    model = arti.load_urdf(go2_path, free_floating_base=True).to_float32()
    q = np.stack([np.asarray(arti.random_configuration(model, seed=i)) for i in range(ROBOTS)])
    as_tensor = lambda x: torch.tensor(x, dtype=torch.float32, device="cuda")
    v = as_tensor(np.random.default_rng(0).uniform(-1, 1, (ROBOTS, model.nv)))
    batch = cu.Batch32(cu.DeviceModel32(model), model, ROBOTS)
    batch.upload_cuda(q=as_tensor(q), v=v, tau=v)
    frames = [model.frame_index("FL_foot")]
    for result in (cu.aba_cuda(batch), cu.rnea_cuda(batch), cu.crba_cuda(batch),
                   cu.aba_derivatives_cuda(batch), cu.frame_kinematics_cuda(batch, frames),
                   cu.centroidal_momentum_cuda(batch)):
        for tensor in outputs(result):
            assert tensor.dtype == torch.float32
