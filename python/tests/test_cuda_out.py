"""articulus.cuda's tensor calls write into the tensors of out= instead of allocating, and a batch
allocates its device arrays once: per-robot uploads, contact sets and the calls' scratch reuse
them."""
import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")

cu = arti.cuda
pytestmark = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")

ROBOTS = 32


@pytest.fixture(scope="module")
def go2(go2_path):
    return arti.load_urdf(go2_path, free_floating_base=True)


def state(model, seed=0):
    rng = np.random.default_rng(seed)
    q = np.stack([np.asarray(arti.random_configuration(model, seed=seed + i)) for i in range(ROBOTS)])
    as_tensor = lambda x: torch.tensor(x, dtype=torch.float64, device="cuda")
    return (as_tensor(q), as_tensor(rng.uniform(-1, 1, (ROBOTS, model.nv))),
            as_tensor(rng.uniform(-1, 1, (ROBOTS, model.nv))))


def batch(model, q, v, x, key="tau"):
    b = cu.Batch(cu.DeviceModel(model), model, ROBOTS)
    b.upload_cuda(q=q, v=v, **{key: x})
    return b


def nan_like(tensor):
    return torch.full_like(tensor, float("nan"))


def test_out_receives_every_output_of_a_tuple(go2):
    q, v, tau = state(go2)
    b = batch(go2, q, v, tau)
    expected = cu.aba_derivatives_cuda(b)
    nv = go2.nv
    # Matrices as (batch, nv, nv): any contiguous shape with the batch first and the right size.
    out = tuple(torch.full((ROBOTS, nv, nv), float("nan"), dtype=torch.float64, device="cuda")
                for _ in range(3)) + (torch.empty(ROBOTS, nv, dtype=torch.float64, device="cuda"),)
    result = cu.aba_derivatives_cuda(b, out=out)
    for given, got, want in zip(out, result, expected):
        assert got is given
        assert torch.equal(got.reshape(want.shape), want)


def test_out_entries_may_be_none_and_skipped_outputs_ignore_theirs(go2):
    q, v, tau = state(go2)
    b = batch(go2, q, v, tau)
    frames = [go2.frame_index("FL_foot"), go2.frame_index("RR_foot")]
    pose = torch.empty(ROBOTS, 24, dtype=torch.float64, device="cuda")
    result = cu.frame_kinematics_cuda(b, frames, out=(pose, None, None))
    expected = cu.frame_kinematics_cuda(b, frames)
    assert result[0] is pose and torch.equal(pose, expected[0])
    assert result[1] is None and result[2] is None
    # A velocity entry is ignored when the velocity is not computed.
    unused = torch.empty(ROBOTS, 12, dtype=torch.float64, device="cuda")
    assert cu.frame_kinematics_cuda(b, frames, out=(None, unused, None))[1] is None
    rnea = torch.empty(ROBOTS, go2.nv, dtype=torch.float64, device="cuda")
    assert cu.rnea_cuda(b, out=rnea) is rnea     # one output: the tensor itself


def test_out_is_checked(go2):
    q, v, tau = state(go2)
    b = batch(go2, q, v, tau)
    nv = go2.nv
    wrong = {
        "dtype": torch.empty(ROBOTS, nv, dtype=torch.float32, device="cuda"),
        "size": torch.empty(ROBOTS, nv + 1, dtype=torch.float64, device="cuda"),
        "batch": torch.empty(ROBOTS + 1, nv, dtype=torch.float64, device="cuda"),
        "device": torch.empty(ROBOTS, nv, dtype=torch.float64),
        "layout": torch.empty(nv, ROBOTS, dtype=torch.float64, device="cuda").T,
    }
    for what, tensor in wrong.items():
        with pytest.raises(ValueError):
            cu.aba_cuda(b, out=tensor)
    with pytest.raises(ValueError):          # one entry per output
        cu.aba_derivatives_cuda(b, out=(None, None))
    with pytest.raises(ValueError):          # a call with several outputs takes a sequence
        cu.aba_derivatives_cuda(b, out=torch.empty(ROBOTS, nv * nv, dtype=torch.float64,
                                                     device="cuda"))


def test_contact_jacobian_is_written_robot_major_into_out(go2):
    q, v, tau = state(go2)
    contacts = arti.ContactSet(go2, [("FL_foot", arti.ContactKind.POINT),
                                     ("RR_foot", arti.ContactKind.WRENCH, arti.ReferenceFrame.LOCAL)])
    b = batch(go2, q, v, tau)
    b.upload_contacts(contacts)
    host = cu.Batch(cu.DeviceModel(go2), go2, ROBOTS)
    host.upload(q=q.cpu().numpy(), v=v.cpu().numpy(), tau=tau.cpu().numpy())
    host.upload_contacts(contacts)
    rows = contacts.force_dimension
    out = torch.full((ROBOTS, go2.nv * rows), float("nan"), dtype=torch.float64, device="cuda")
    Jc = cu.contact_jacobian_cuda(b, out=out)
    assert Jc is out
    reference = np.asarray(cu.contact_jacobian(host))      # (batch, rows, nv)
    np.testing.assert_array_equal(Jc.reshape(ROBOTS, go2.nv, rows).transpose(1, 2).cpu().numpy(),
                                  reference)


def test_manifold_calls_take_out():
    xi = torch.randn(ROBOTS, 6, dtype=torch.float64, device="cuda")
    pose = torch.empty(ROBOTS, 7, dtype=torch.float64, device="cuda")
    assert cu.se3_exp_cuda(xi, out=pose) is pose
    assert torch.equal(pose, cu.se3_exp_cuda(xi))
    composed = torch.empty_like(pose)
    assert cu.se3_compose_cuda(pose, pose, out=composed) is composed
    assert torch.equal(composed, cu.se3_compose_cuda(pose, pose))
    bar = torch.randn(ROBOTS, 6, dtype=torch.float64, device="cuda")
    out = (torch.empty_like(bar), None)
    first, second = cu.se3_compose_vjp_cuda(pose, bar, out=out)
    want = cu.se3_compose_vjp_cuda(pose, bar)
    assert first is out[0] and torch.equal(first, want[0]) and torch.equal(second, want[1])


def allocations():
    torch.cuda.synchronize()
    return torch.cuda.memory_stats()["allocation.all.allocated"]


def test_calls_with_out_allocate_nothing(go2):
    q, v, tau = state(go2)
    b = batch(go2, q, v, tau)
    nv = go2.nv
    derivatives = tuple(torch.empty(ROBOTS, nv * nv, dtype=torch.float64, device="cuda")
                        for _ in range(3)) + (torch.empty(ROBOTS, nv, dtype=torch.float64,
                                                          device="cuda"),)
    a = torch.empty(ROBOTS, nv, dtype=torch.float64, device="cuda")
    contacts = arti.ContactSet(go2, [("FL_foot", arti.ContactKind.POINT)])
    b.upload_contacts(contacts)
    Jc = torch.empty(ROBOTS, nv * 3, dtype=torch.float64, device="cuda")
    y = torch.empty(ROBOTS, nv, dtype=torch.float64, device="cuda")

    def step():
        b.upload_cuda(q=q, v=v, tau=tau)
        cu.aba_derivatives_cuda(b, out=derivatives)
        cu.aba_cuda(b, out=a)
        cu.contact_jacobian_cuda(b, out=Jc)
        cu.contact_jacobian_transpose_matvec_cuda(b, out=y)   # through the batch's scratch

    step()
    before = allocations()
    for _ in range(10):
        step()
    assert allocations() == before


def free_memory():
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0]


def test_uploads_and_contact_sets_reuse_the_batch_arrays(go2):
    q, v, tau = state(go2)
    b = batch(go2, q, v, tau)
    robots = list(range(0, ROBOTS, 2))
    bodies = [go2.inertia(body) for body in range(go2.num_bodies)]
    k = len(robots)
    mass = np.repeat(np.array([i.mass for i in bodies])[None], k, axis=0)
    com = np.repeat(np.array([i.com for i in bodies])[None], k, axis=0)
    inertia_com = np.repeat(np.array([i.inertia_com for i in bodies])[None], k, axis=0)
    gravity = np.repeat(np.array([[0.0, 0.0, -9.81]]), k, axis=0)
    sets = [arti.ContactSet(go2, [("FL_foot", arti.ContactKind.POINT)]),
            arti.ContactSet(go2, [("FL_foot", arti.ContactKind.POINT),
                                  ("RR_foot", arti.ContactKind.WRENCH)])]

    def step(k):
        b.upload_inertias(mass, com, inertia_com, robots=robots)
        b.upload_gravity(gravity, robots=robots)
        b.upload_contacts(sets[k % 2])        # alternating sizes: the larger set's arrays serve both
        cu.contact_jacobian(b)                 # host calls: their device scratch is the batch's
        cu.contact_acceleration(b)
        b.clear_contacts()

    for k in range(2):
        step(k)
    before = free_memory()
    for k in range(20):
        step(k)
    assert free_memory() == before


def test_contact_sets_of_any_size_after_growing_and_reallocating(go2):
    q, v, a = state(go2)          # the contact accelerations read q, v and a
    K, R = arti.ContactKind, arti.ReferenceFrame
    small = arti.ContactSet(go2, [("FR_foot", K.POINT)])
    large = arti.ContactSet(go2, [("FL_foot", K.WRENCH, R.LOCAL), ("RR_foot", K.WRENCH),
                                  ("RL_foot", K.POINT)])
    b = batch(go2, q, v, a, key="a")

    def reference(contacts):
        fresh = batch(go2, q, v, a, key="a")
        fresh.upload_contacts(contacts)
        return cu.contact_jacobian_cuda(fresh), cu.contact_acceleration_cuda(fresh)

    for contacts, reallocate in ((small, False), (large, False), (small, False), (small, True),
                                 (large, False)):
        b.upload_contacts(contacts, reallocate=reallocate)
        for got, want in zip((cu.contact_jacobian_cuda(b), cu.contact_acceleration_cuda(b)),
                             reference(contacts)):
            assert torch.equal(got, want)


def allocation_stream(tensor):
    """The stream PyTorch's caching allocator assigned `tensor`'s memory to."""
    address = tensor.data_ptr()
    for segment in torch.cuda.memory._snapshot()["segments"]:
        if segment["address"] <= address < segment["address"] + segment["total_size"]:
            return segment["stream"]
    raise AssertionError("tensor not found in the allocator's snapshot")


def test_outputs_are_allocated_on_the_calls_stream(go2):
    """An output a call allocates belongs to its stream=, not to PyTorch's current one: memory free
    there, and freed after the call's work there."""
    q, v, tau = state(go2)
    b = batch(go2, q, v, tau)
    xi = torch.zeros(ROBOTS, 6, dtype=torch.float64, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    current = torch.cuda.current_stream().cuda_stream
    outputs = {
        "aba": cu.aba_cuda(b, stream=side.cuda_stream),                      # the batch's calls
        "se3_exp": cu.se3_exp_cuda(xi, stream=side.cuda_stream),             # the manifold maps
        "frame_kinematics": cu.frame_kinematics_cuda(
            b, [go2.frame_index("FL_foot")], stream=side.cuda_stream)[0],
    }
    torch.cuda.synchronize()
    for name, tensor in outputs.items():
        assert allocation_stream(tensor) == side.cuda_stream, name
    assert allocation_stream(cu.aba_cuda(b)) == current      # stream= the current one
    with torch.cuda.stream(side):
        assert allocation_stream(cu.aba_cuda(b, stream=0)) == 0
