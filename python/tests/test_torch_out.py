"""articulus.torch's out=: an op writes its result into the caller's tensors (on CUDA without
allocating), and, as in PyTorch, is not differentiated when given one."""
import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

cu = arti.cuda
HAS_CUDA = cu is not None and cu.is_available() and torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if HAS_CUDA else [])
ROBOTS = 16


def panda(path):
    return arti.load_urdf(str(path), constrain_mimic_joints=True)


@pytest.fixture(scope="module")
def model():
    import pathlib
    path = pathlib.Path(__file__).resolve().parents[2] / "assets" / "urdf" / "panda" / "panda.urdf"
    if not path.exists() or not arti.has_urdf:
        pytest.skip("the URDF assets or the URDF loader are not available")
    return panda(path)


def state(model, device):
    rng = np.random.default_rng(0)
    q = np.stack([np.asarray(arti.random_configuration(model, seed=i)) for i in range(ROBOTS)])
    as_tensor = lambda x: torch.tensor(x, dtype=torch.float64, device=device)
    return as_tensor(q), as_tensor(rng.uniform(-1, 1, (ROBOTS, model.nv))), \
        as_tensor(rng.uniform(-1, 1, (ROBOTS, model.nv)))


@pytest.mark.parametrize("device", DEVICES)
def test_out_holds_the_result(model, device):
    q, v, x = state(model, device)
    for op, args in ((at.aba, (q, v, x)), (at.rnea, (q, v, x)), (at.mass_matvec, (q, x)),
                     (at.nonlinear_effects, (q, v)), (at.coriolis_matvec, (q, v, x)),
                     (at.potential_energy, (q,))):
        expected = op(model, *args)
        out = torch.full_like(expected, float("nan"))
        assert op(model, *args, out=out) is out
        assert torch.equal(out, expected), op.__name__


@pytest.mark.parametrize("device", DEVICES)
def test_out_of_several_outputs(model, device):
    q, _, _ = state(model, device)
    frames = [model.frame_index("panda_ee")]
    rotation, position = at.frame_placement(model, q, frames)
    given = torch.full_like(rotation, float("nan"))
    got_rotation, got_position = at.frame_placement(model, q, frames, out=(given, None))
    assert got_rotation is given and torch.equal(given, rotation)
    assert torch.equal(got_position, position)


def test_out_is_not_differentiated(model):
    q, v, x = state(model, "cpu")
    out = torch.empty_like(v)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        at.aba(model, q.requires_grad_(), v, x, out=out)
    with torch.no_grad():
        assert at.aba(model, q, v, x, out=out) is out
    assert at.aba(model, q.detach(), v, x, out=out) is out


def test_out_is_checked(model):
    q, v, x = state(model, "cpu")
    with pytest.raises(ValueError):
        at.aba(model, q, v, x, out=torch.empty(ROBOTS, model.nv + 1, dtype=torch.float64))
    with pytest.raises(ValueError):
        at.aba(model, q, v, x, out=torch.empty(ROBOTS, model.nv, dtype=torch.float32))
    with pytest.raises(TypeError):                     # one entry per output
        at.frame_placement(model, q, [model.frame_index("panda_ee")], out=(None,))
    with pytest.raises(TypeError):                     # a pose is not a tensor
        at.frame_pose(model, q, model.frame_index("panda_ee"), out=torch.empty(ROBOTS, 7))


@pytest.mark.skipif(not HAS_CUDA, reason="no CUDA build or device available")
def test_cuda_ops_with_out_allocate_nothing(model):
    q, v, x = state(model, "cuda")
    out = torch.empty_like(v)
    calls = [lambda: at.aba(model, q, v, x, out=out), lambda: at.rnea(model, q, v, x, out=out),
             lambda: at.mass_matvec(model, q, x, out=out),
             lambda: at.inverse_mass_matvec(model, q, x, out=out),
             lambda: at.nonlinear_effects(model, q, v, out=out),
             lambda: at.coriolis_matvec(model, q, v, x, out=out)]
    with torch.no_grad():
        for call in calls:
            call()
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        for _ in range(5):
            for call in calls:
                assert call() is out
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before


@pytest.mark.skipif(not HAS_CUDA, reason="no CUDA build or device available")
def test_nested_ops_leave_the_callers_out_alone(model):
    # aba with contacts runs other ops inside; only the outer one writes into out=.
    q, v, x = state(model, "cuda")
    contacts = arti.ContactSet(model, [("panda_ee", arti.ContactKind.POINT)])
    forces = torch.randn(ROBOTS, contacts.force_dimension, dtype=torch.float64, device="cuda")
    expected = at.aba(model, q, v, x, contacts=contacts, contact_forces=forces)
    out = torch.full_like(expected, float("nan"))
    assert at.aba(model, q, v, x, contacts=contacts, contact_forces=forces, out=out) is out
    assert torch.equal(out, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_non_contiguous_out_receives_a_copy(model, device):
    """A non-contiguous out= (a transposed view) gets the result copied in, on either device."""
    q, v, x = state(model, device)
    expected = at.aba(model, q, v, x)
    out = torch.full((model.nv, ROBOTS), float("nan"), dtype=torch.float64, device=device).t()
    assert at.aba(model, q, v, x, out=out) is out
    assert torch.equal(out, expected)


def test_all_lists_each_name_once():
    assert len(arti.__all__) == len(set(arti.__all__))


def test_torch_exposes_only_its_api():
    """Every public name of articulus.torch is in its __all__ (no stray module imports)."""
    assert [name for name in dir(at) if not name.startswith("_") and name not in at.__all__] == []
