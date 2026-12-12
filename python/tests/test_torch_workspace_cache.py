"""articulus.torch's workspace caches release the workspaces of models (and the contact batches of
contact sets) that nothing else holds, keep those of models still in use, and never free a workspace
a live graph still needs."""
import gc

import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

cu = arti.cuda
needs_cuda = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")


def entries(cache, model):
    return sum(1 for entry in cache.values() if entry[0] is model)


def zeros(model, device, requires_grad=False):
    return torch.zeros(16, model.nq, dtype=torch.float64, device=device, requires_grad=requires_grad)


def check_releases(go2_path, device, cache):
    q = None
    for _ in range(4):           # a new model every step, the previous one dropped
        model = arti.load_urdf(go2_path)
        q = zeros(model, device)
        at.aba(model, q, q, q)
    assert len(cache) == 1 and entries(cache, model) == 1

    kept = model                 # a model still held keeps its workspace
    other = arti.load_urdf(go2_path)
    at.aba(other, q, q, q)
    assert entries(cache, kept) == 1 and entries(cache, other) == 1

    # A graph outlives its model and the purge of its workspace: backward still works.
    doomed = arti.load_urdf(go2_path)
    leaf = zeros(doomed, device, requires_grad=True)
    acceleration = at.aba(doomed, leaf, leaf.detach(), leaf.detach())
    del doomed, kept, other, model
    gc.collect()
    for _ in range(2):
        at.aba(arti.load_urdf(go2_path), q, q, q)
    acceleration.sum().backward()
    assert torch.isfinite(leaf.grad).all()


def test_cpu_cache_releases_dropped_models(go2_path):
    check_releases(go2_path, "cpu", at._WORKSPACE_CACHE)


@needs_cuda
def test_cuda_cache_releases_dropped_models(go2_path):
    check_releases(go2_path, "cuda", at._CUDA_WORKSPACE_CACHE)


@needs_cuda
def test_cuda_contact_cache_releases_dropped_contact_sets(go2_path):
    model = arti.load_urdf(go2_path)
    q = zeros(model, "cuda")
    for _ in range(4):           # a new contact set every step, the previous one dropped
        contacts = arti.ContactSet(model, [("FL_foot", arti.ContactKind.POINT)])
        at.contact_acceleration(model, contacts, q, q, q)
    assert sum(1 for entry in at._CUDA_CONTACT_CACHE.values() if entry[1] is contacts) == 1
    assert len([e for e in at._CUDA_CONTACT_CACHE.values() if e[0] is model]) == 1

    kept = contacts
    other = arti.ContactSet(model, [("FR_foot", arti.ContactKind.POINT)])
    at.contact_acceleration(model, other, q, q, q)
    assert any(entry[1] is kept for entry in at._CUDA_CONTACT_CACHE.values())


def test_param_cpu_cache_releases_dropped_models(go2_path):
    q = None
    for _ in range(4):
        model = arti.load_urdf(go2_path)
        q = zeros(model, "cpu")
        mass = torch.ones(16, model.num_bodies, dtype=torch.float64)
        at.aba(model, q, q, q, mass=mass)
    assert len(at._PARAM_CPU_CACHE) == 1
    assert entries(at._PARAM_CPU_CACHE, model) == 1
    assert all(entry[0] is model for entry in at._NOMINAL_PARAM_CACHE.values())


def test_torch_wrappers_and_param_guards(go2_path):
    import inspect

    for name in ("tangent_group", "clear_parameter_overrides", "clear_traced_objects_cache"):
        assert "out" not in inspect.signature(getattr(at, name)).parameters

    model = arti.load_urdf(go2_path)
    q = zeros(model, "cpu")
    ws = at.make_workspace(model, 16, device="cpu")
    mass = torch.ones(16, model.num_bodies, dtype=torch.float64)
    with pytest.raises(ValueError, match="workspace="):
        at.aba(model, q, q, q, mass=mass, workspace=ws)

    raw_pose7 = torch.zeros(16, model.num_bodies, 7, dtype=torch.float64, requires_grad=True)
    with pytest.raises(ValueError, match="SE3"):
        at.aba(model, q, q, q, placements=raw_pose7)
