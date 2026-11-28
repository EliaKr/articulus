"""articulus.cuda's tensor calls with no copy in or out: given a DeviceModel and the input tensors
(rnea_cuda(device_model, q, v, a)), or on a batch bound to the caller's tensors (Batch.bind), they
read the inputs in place and write the outputs in place, with the results of upload_cuda and the
call."""
import numpy as np
import pytest

import articulus as arti
from conftest import make_tree

torch = pytest.importorskip("torch")

cu = arti.cuda
pytestmark = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")

ROBOTS = 33

# Each call: its inputs, uploaded with upload_cuda (the state) or upload_tangents_cuda /
# upload_cotangents_cuda, and its number of outputs.
CALLS = {
    "rnea_cuda": (("q", "v", "a"), 1),
    "aba_cuda": (("q", "v", "tau"), 1),
    "crba_cuda": (("q",), 1),
    "inverse_mass_matrix_cuda": (("q",), 1),
    "rnea_derivatives_cuda": (("q", "v", "a"), 2),
    "aba_derivatives_cuda": (("q", "v", "tau"), 4),
    "rnea_jvp_cuda": (("q", "v", "a", "dq", "dv", "da"), 1),
    "aba_jvp_cuda": (("q", "v", "tau", "dq", "dv", "dtau"), 1),
    "rnea_vjp_cuda": (("q", "v", "a", "tau_bar"), 4),
    "aba_vjp_cuda": (("q", "v", "tau", "a_bar"), 4),
}
STATE, TANGENTS, COTANGENTS = ("q", "v", "a", "tau"), ("dq", "dv", "da", "dtau"), ("tau_bar", "a_bar")


def setup(model, dtype, seed=0):
    rng = np.random.default_rng(seed)
    q = np.stack([np.asarray(arti.random_configuration(model, seed=seed + i)) for i in range(ROBOTS)])
    tensor = lambda x: torch.tensor(x, dtype=dtype, device="cuda")
    inputs = {"q": tensor(q)}
    for name in STATE[1:] + TANGENTS + COTANGENTS:
        inputs[name] = tensor(rng.uniform(-1, 1, (ROBOTS, model.nv)))
    single = dtype == torch.float32
    if single:
        model = model.to_float32()
    device = (cu.DeviceModel32 if single else cu.DeviceModel)(model)
    make = lambda: (cu.Batch32 if single else cu.Batch)(device, model, ROBOTS)
    return model, device, make, inputs


def go2_setup(go2_path):
    return setup(arti.load_urdf(go2_path, free_floating_base=True), torch.float64)


def upload(batch, inputs, names):
    batch.upload_cuda(**{n: inputs[n] for n in names if n in STATE})
    if any(n in TANGENTS for n in names):
        batch.upload_tangents_cuda(**{n: inputs[n] for n in names if n in TANGENTS})
    if any(n in COTANGENTS for n in names):
        batch.upload_cotangents_cuda(**{n: inputs[n] for n in names if n in COTANGENTS})


def as_tuple(result):
    return result if isinstance(result, tuple) else (result,)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("mimic", [False, True])
@pytest.mark.parametrize("name", sorted(CALLS))
def test_device_model_calls_match_upload(name, mimic, dtype):
    model, device, make, inputs = setup(make_tree(3, floating=True, mimic=mimic), dtype)
    names, count = CALLS[name]
    call = getattr(cu, name)
    uploaded = make()
    upload(uploaded, inputs, names)
    expected = as_tuple(call(uploaded))
    args = [inputs[n] for n in names]
    for got, want in zip(as_tuple(call(device, *args)), expected):
        assert torch.equal(got, want)
    out = tuple(torch.full_like(t, float("nan")) for t in expected)
    written = as_tuple(call(device, *args, out=out if count > 1 else out[0]))
    for got, put, want in zip(written, out, expected):
        assert got is put and torch.equal(got, want)
    device.clear_scratch()


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("mimic", [False, True])
@pytest.mark.parametrize("name", sorted(CALLS))
def test_bound_batch_calls_match_upload(name, mimic, dtype):
    model, device, make, inputs = setup(make_tree(3, floating=True, mimic=mimic), dtype)
    names, count = CALLS[name]
    call = getattr(cu, name)
    uploaded = make()
    upload(uploaded, inputs, names)
    expected = [t.clone() for t in as_tuple(call(uploaded))]
    # The outputs a batch can bind, in the call's order; the others are copied out.
    outputs = {
        "rnea_cuda": ("tau",), "aba_cuda": ("a",), "crba_cuda": ("mass_matrix",),
        "inverse_mass_matrix_cuda": ("inverse_mass_matrix",),
        "rnea_derivatives_cuda": ("dtau_dq", "dtau_dv"),
        "aba_derivatives_cuda": ("ddq_dq", "ddq_dv", "inverse_mass_matrix", "a"),
        "rnea_jvp_cuda": ("rnea_jvp_dtau",), "aba_jvp_cuda": ("aba_jvp_da",),
        "rnea_vjp_cuda": ("tau", "rnea_vjp_q_bar", "rnea_vjp_v_bar", "rnea_vjp_a_bar"),
        "aba_vjp_cuda": ("a", "aba_vjp_tau_bar", "aba_vjp_q_bar", "aba_vjp_v_bar"),
    }[name]
    bound = {n: torch.full_like(t, float("nan")) for n, t in zip(outputs, expected)}
    batch = make()
    batch.bind(**{n: inputs[n] for n in names}, **bound)
    for got, n, want in zip(as_tuple(call(batch)), outputs, expected):
        assert got is bound[n] and torch.equal(got, want)


def test_bound_batch_reads_and_writes_the_bound_tensors(go2_path):
    model, device, make, inputs = go2_setup(go2_path)
    nv = model.nv
    reference = make()
    reference.upload_cuda(q=inputs["q"], v=inputs["v"], tau=inputs["tau"])
    expected = [t.clone() for t in cu.aba_derivatives_cuda(reference)]
    expected_M = cu.crba_cuda(reference).clone()

    batch = make()
    q, v, tau = (inputs[n].clone() for n in ("q", "v", "tau"))
    nan = lambda *shape: torch.full(shape, float("nan"), dtype=torch.float64, device="cuda")  # noqa: E731
    dq, dv, minv, a, M = (nan(ROBOTS, nv, nv), nan(ROBOTS, nv, nv), nan(ROBOTS, nv * nv), nan(ROBOTS, nv),
                          nan(ROBOTS, nv, nv))
    batch.bind(q=q, v=v, tau=tau, ddq_dq=dq, ddq_dv=dv, inverse_mass_matrix=minv, a=a, mass_matrix=M)
    assert set(batch.bound) == {"q", "v", "tau", "ddq_dq", "ddq_dv", "inverse_mass_matrix", "a", "mass_matrix"}
    result = cu.aba_derivatives_cuda(batch)
    for got, bound, want in zip(result, (dq, dv, minv, a), expected):
        assert got is bound and torch.equal(got.reshape(want.shape), want)
    assert cu.crba_cuda(batch) is M and torch.equal(M.reshape(expected_M.shape), expected_M)

    # out= wins over a bound output: written there, the bound tensor left as it is.
    M.fill_(float("nan"))
    out = torch.empty_like(expected_M)
    assert cu.crba_cuda(batch, out=out) is out and torch.equal(out, expected_M)
    assert M.isnan().all()
    # An output not bound is computed in the batch and copied out.
    assert torch.equal(cu.rnea_cuda(batch), cu.rnea_cuda(reference))

    # A bound input written in place is read again.
    q.copy_(inputs["q"].flip(0))
    reference.upload_cuda(q=q)
    assert torch.equal(cu.crba_cuda(batch).reshape(expected_M.shape), cu.crba_cuda(reference))
    # Calls without bindable outputs read the bound inputs too.
    assert torch.equal(cu.forward_kinematics_cuda(batch), cu.forward_kinematics_cuda(reference))

    batch.unbind("mass_matrix")
    assert "mass_matrix" not in batch.bound
    fresh = cu.crba_cuda(batch)
    assert fresh is not M and torch.equal(fresh, cu.crba_cuda(reference))
    batch.unbind()
    assert batch.bound == {}


def test_an_input_written_in_place_is_read_again(go2_path):
    model, device, make, inputs = go2_setup(go2_path)
    q = inputs["q"].clone()
    first = cu.crba_cuda(device, q).clone()
    q.copy_(inputs["q"].flip(0))
    second = cu.crba_cuda(device, q)
    reference = make()
    reference.upload_cuda(q=q)
    assert not torch.equal(first, second)
    assert torch.equal(second, cu.crba_cuda(reference))


def test_aliased_inputs_and_outputs(go2_path):
    model, device, make, inputs = go2_setup(go2_path)
    q, v = inputs["q"], inputs["v"]
    reference = make()
    reference.upload_cuda(q=q, v=v, a=v)
    expected = cu.rnea_cuda(reference).clone()
    # One tensor for both v and a.
    assert torch.equal(cu.rnea_cuda(device, q, v, v), expected)
    # out= aliasing an input: computed in the batch, then copied out.
    a = v.clone()
    assert cu.rnea_cuda(device, q, v, a, out=a) is a
    assert torch.equal(a, expected)


def test_ordered_on_the_given_stream(go2_path):
    model, device, make, inputs = go2_setup(go2_path)
    reference = make()
    reference.upload_cuda(q=inputs["q"], v=inputs["v"], tau=inputs["tau"])
    expected = cu.aba_cuda(reference).clone()
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        # Produced on the side stream right before the call reads them there.
        q, v, tau = (inputs[n] * 1.0 for n in ("q", "v", "tau"))
        a = cu.aba_cuda(device, q, v, tau, stream=side.cuda_stream)
    side.synchronize()
    assert torch.equal(a, expected)


def test_inputs_are_checked(go2_path):
    model, device, make, inputs = go2_setup(go2_path)
    q, v, a = inputs["q"], inputs["v"], inputs["a"]
    with pytest.raises(ValueError, match="v must have shape"):
        cu.rnea_cuda(device, q, q, a)
    with pytest.raises(ValueError, match="a must have shape"):
        cu.rnea_cuda(device, q, v, a[:-1])
    with pytest.raises(ValueError, match="must be on CUDA device"):
        cu.crba_cuda(device, q.cpu())
    with pytest.raises(ValueError, match="must be float64"):
        cu.crba_cuda(device, q.float())
    with pytest.raises(ValueError, match="contiguous"):
        cu.rnea_cuda(device, q, v.t().contiguous().t(), a)
    with pytest.raises(ValueError, match="torch tensor"):
        cu.crba_cuda(device, q.cpu().numpy())
    with pytest.raises(TypeError):  # a batch takes its inputs uploaded or bound, not per call
        cu.crba_cuda(make(), q=q)


def test_bind_is_checked(go2_path):
    model, device, make, inputs = go2_setup(go2_path)
    batch = make()
    with pytest.raises(ValueError, match="no array named"):
        batch.bind(x=inputs["q"])
    with pytest.raises(ValueError, match="rows of"):
        batch.bind(v=inputs["q"])
    with pytest.raises(ValueError, match="float64"):
        batch.bind(v=inputs["v"].float())
    with pytest.raises(ValueError, match="overlaps"):
        batch.bind(v=inputs["v"], a=inputs["v"])
    batch.unbind()
    # None unbinds.
    batch.bind(q=inputs["q"])
    batch.bind(q=None)
    assert batch.bound == {}


def test_torch_layer_binds_and_handles_aliased_inputs(go2_path):
    import articulus.torch as at
    model = arti.load_urdf(go2_path)
    _, device, make, inputs = setup(model, torch.float64)
    q, v, tau = inputs["q"], inputs["v"], inputs["tau"]
    reference = make()
    reference.upload_cuda(q=q, v=v, tau=tau)
    assert torch.equal(at.aba(model, q, v, tau), cu.aba_cuda(reference))
    # One tensor for both v and a: uploaded instead of bound.
    reference.upload_cuda(q=q, v=v, a=v)
    assert torch.equal(at.rnea(model, q, v, v), cu.rnea_cuda(reference))


# The DeviceModel forms of the other calls: positional tensors (name, the batch array the batch form
# reads it from), then extra arguments built by `extras(model, inputs)`.
FRAME = lambda model, inputs: (model.num_frames - 1,)  # noqa: E731
BODY = lambda model, inputs: (model.num_bodies - 1,)  # noqa: E731
SUBSET = {
    "mass_matvec_cuda": ("q x:da", None), "mass_matvec_vjp_cuda": ("q x:da y_bar:y_bar", None),
    "inverse_mass_matvec_cuda": ("q x:dtau", None),
    "inverse_mass_matvec_vjp_cuda": ("q x:dtau y_bar:y_bar", None),
    "nonlinear_effects_cuda": ("q v", None), "nonlinear_effects_jvp_cuda": ("q v dq dv", None),
    "nonlinear_effects_vjp_cuda": ("q v y_bar:tau_bar", None),
    "generalized_gravity_cuda": ("q", None), "generalized_gravity_jvp_cuda": ("q dq", None),
    "generalized_gravity_vjp_cuda": ("q y_bar:tau_bar", None),
    "potential_energy_cuda": ("q", None), "potential_energy_vjp_cuda": ("q", None),
    "kinetic_energy_cuda": ("q v", None), "kinetic_energy_vjp_cuda": ("q v", None),
    "coriolis_matvec_cuda": ("q v x:a", None), "coriolis_transpose_matvec_cuda": ("q v x:a", None),
    "coriolis_matvec_jvp_cuda": ("q v x:a dq dv dx:da", None),
    "coriolis_transpose_matvec_jvp_cuda": ("q v x:a dq dv dx:da", None),
    "coriolis_matvec_vjp_cuda": ("q v x:a y_bar:tau_bar", None),
    "coriolis_transpose_matvec_vjp_cuda": ("q v x:a y_bar:tau_bar", None),
    "center_of_mass_jvp_cuda": ("q dq", None),
    "center_of_mass_vjp_cuda": ("q", lambda model, inputs: (inputs["com_bar"],)),
    "frame_jacobian_cuda": ("q", FRAME), "frame_jacobian_jvp_cuda": ("q dq", FRAME),
    "frame_jacobian_vjp_cuda": ("q", lambda model, inputs: (model.num_frames - 1, inputs["J_bar"])),
    "body_jacobian_cuda": ("q", BODY), "body_jacobian_jvp_cuda": ("q dq", BODY),
    "body_jacobian_vjp_cuda": ("q", lambda model, inputs: (model.num_bodies - 1, inputs["J_bar"])),
    "frame_jacobian_time_derivative_cuda": ("q v", FRAME),
    "body_jacobian_time_derivative_cuda": ("q v", BODY),
    "frame_velocity_derivatives_cuda": ("q v", FRAME),
    "body_velocity_derivatives_cuda": ("q v", BODY),
}


def subset_inputs(model, inputs):
    nv = model.nv
    more = dict(inputs)
    for name in ("x", "dx", "y_bar"):
        more[name] = torch.randn_like(inputs["v"])
    more["com_bar"] = torch.randn(ROBOTS, 3, dtype=inputs["v"].dtype, device="cuda")
    more["J_bar"] = torch.randn(ROBOTS, 6 * nv, dtype=inputs["v"].dtype, device="cuda")
    return more


def upload_arrays(batch, arrays):
    state = {k: v for k, v in arrays.items() if k in STATE}
    tangents = {k: v for k, v in arrays.items() if k in TANGENTS}
    cotangents = {k: v for k, v in arrays.items() if k in COTANGENTS + ("y_bar",)}
    batch.upload_cuda(**state)
    if tangents:
        batch.upload_tangents_cuda(**tangents)
    if cotangents:
        batch.upload_cotangents_cuda(**cotangents)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("name", sorted(SUBSET))
def test_device_model_subset_matches_upload(name, dtype, go2_path):
    model, device, make, inputs = setup(arti.load_urdf(go2_path, free_floating_base=True), dtype)
    inputs = subset_inputs(model, inputs)
    spec, extras = SUBSET[name]
    tensors = [t.split(":") for t in spec.split()]
    tensors = [(t[0], t[1] if len(t) > 1 else t[0]) for t in tensors]
    extra = extras(model, inputs) if extras else ()
    call = getattr(cu, name)
    reference = make()
    upload_arrays(reference, {array: inputs[t] for t, array in tensors})
    expected = [t.clone() for t in as_tuple(call(reference, *extra))]
    got = as_tuple(call(device, *(inputs[t] for t, _ in tensors), *extra))
    assert len(got) == len(expected)
    for g, w in zip(got, expected):
        assert torch.equal(g, w)
    # out= is written in place.
    out = tuple(torch.full_like(t, float("nan")) for t in expected)
    written = as_tuple(call(device, *(inputs[t] for t, _ in tensors), *extra,
                            out=out if len(out) > 1 else out[0]))
    for g, o, w in zip(written, out, expected):
        assert g is o and torch.equal(g, w)


def test_device_model_center_of_mass(go2_path):
    model, device, make, inputs = go2_setup(go2_path)
    q, v, a = inputs["q"], inputs["v"], inputs["a"]
    reference = make()
    reference.upload_cuda(q=q, v=v, a=a)
    assert torch.equal(cu.center_of_mass_cuda(device, q), cu.center_of_mass_cuda(reference))
    for got, want in zip(cu.center_of_mass_cuda(device, q, v),
                         cu.center_of_mass_cuda(reference, velocity=True)):
        assert torch.equal(got, want)
    for got, want in zip(cu.center_of_mass_cuda(device, q, v, a),
                         cu.center_of_mass_cuda(reference, velocity=True, acceleration=True)):
        assert torch.equal(got, want)


@pytest.mark.parametrize("name", ["integrate_cuda", "difference_cuda", "interpolate_cuda"])
def test_device_model_configuration_and_aliased_out(name, go2_path):
    model, device, make, inputs = go2_setup(go2_path)
    q0 = inputs["q"]
    q1 = inputs["q"].flip(0).contiguous()
    args = {"integrate_cuda": (q0, inputs["v"], 0.01), "difference_cuda": (q0, q1),
            "interpolate_cuda": (q0, q1, 0.3)}[name]
    call = getattr(cu, name)
    expected = call(make(), *args).clone()
    assert torch.equal(call(device, *args), expected)
    # out= aliasing an input: computed in scratch, then copied.
    if name == "difference_cuda":   # v is (batch, nv): alias the output with a slice of q0's rows
        return
    out = args[0].clone()
    aliased = (out,) + args[1:]
    expected = call(make(), *aliased).clone()
    assert call(make(), *aliased, out=out) is out and torch.equal(out, expected)


def test_bound_batch_other_outputs_are_written_in_place(go2_path):
    model, device, make, inputs = go2_setup(go2_path)
    inputs = subset_inputs(model, inputs)
    nv = model.nv
    reference = make()
    reference.upload_cuda(q=inputs["q"], v=inputs["v"], a=inputs["x"])
    reference.upload_tangents_cuda(da=inputs["x"])
    nan = lambda *shape: torch.full(shape, float("nan"), dtype=torch.float64, device="cuda")  # noqa: E731
    Mx, tau, J, com, com_v = nan(ROBOTS, nv), nan(ROBOTS, nv), nan(ROBOTS, 6 * nv), nan(ROBOTS, 3), nan(ROBOTS, 3)
    batch = make()
    batch.bind(q=inputs["q"], v=inputs["v"], a=inputs["x"], da=inputs["x"].clone(), mass_matvec_Mx=Mx,
               tau=tau, jacobian=J, center_of_mass=com, center_of_mass_velocity=com_v)
    assert cu.mass_matvec_cuda(batch) is Mx and torch.equal(Mx, cu.mass_matvec_cuda(reference))
    assert cu.coriolis_matvec_cuda(batch) is tau
    assert torch.equal(tau, cu.coriolis_matvec_cuda(reference))
    frame = model.num_frames - 1
    for reference_frame in (arti.ReferenceFrame.WORLD, arti.ReferenceFrame.LOCAL):
        J.fill_(float("nan"))
        got = cu.frame_jacobian_cuda(batch, frame, reference=reference_frame)
        assert got is J and torch.equal(J, cu.frame_jacobian_cuda(reference, frame, reference=reference_frame))
    got = cu.center_of_mass_cuda(batch, velocity=True)
    want = cu.center_of_mass_cuda(reference, velocity=True)
    assert got[0] is com and got[1] is com_v
    assert torch.equal(com, want[0]) and torch.equal(com_v, want[1])
    batch.unbind()


# The calls taking external wrenches (and, for the JVPs, their tangents), with their inputs.
WRENCH_CALLS = dict(CALLS, nonlinear_effects_cuda=(("q", "v"), 1), nonlinear_effects_jvp_cuda=(("q", "v", "dq", "dv"), 2))
del WRENCH_CALLS["crba_cuda"], WRENCH_CALLS["inverse_mass_matrix_cuda"]


def wrenches(model, dtype, seed):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(-1, 1, (ROBOTS, model.num_bodies, 6)), dtype=dtype, device="cuda")


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("mimic", [False, True])
@pytest.mark.parametrize("name", sorted(WRENCH_CALLS))
def test_external_forces_given_or_bound_match_upload(name, mimic, dtype):
    model, device, make, inputs = setup(make_tree(3, floating=True, mimic=mimic), dtype)
    names, count = WRENCH_CALLS[name]
    call = getattr(cu, name)
    tangents = name.endswith("_jvp_cuda")
    f, df = wrenches(model, dtype, 5), wrenches(model, dtype, 6)
    plain = make()
    upload(plain, inputs, names)
    without = [t.clone() for t in as_tuple(call(plain))]
    uploaded = make()
    upload(uploaded, inputs, names)
    uploaded.upload_external_forces_cuda(f.reshape(ROBOTS, -1), df.reshape(ROBOTS, -1) if tangents else None)
    expected = [t.clone() for t in as_tuple(call(uploaded))]
    assert not all(torch.equal(x, y) for x, y in zip(expected, without))

    extra = {"external_forces": f, **({"external_force_tangents": df} if tangents else {})}
    args = [inputs[n] for n in names]
    for got, want in zip(as_tuple(call(device, *args, **extra)), expected):
        assert torch.equal(got, want)
    flat = {k: t.reshape(ROBOTS, -1) for k, t in extra.items()}
    for got, want in zip(as_tuple(call(device, *args, **flat)), expected):
        assert torch.equal(got, want)
    # The DeviceModel's batch keeps no forces from the call before.
    for got, want in zip(as_tuple(call(device, *args)), without):
        assert torch.equal(got, want)

    batch = make()
    batch.bind(**{n: inputs[n] for n in names}, **flat)
    for got, want in zip(as_tuple(call(batch)), expected):
        assert torch.equal(got, want)
    batch.unbind("external_forces", "external_force_tangents")
    for got, want in zip(as_tuple(call(batch)), without):
        assert torch.equal(got, want)
    device.clear_scratch()


def test_bound_external_forces_read_in_place_and_unbind_restores(go2_path):
    model, device, make, inputs = go2_setup(go2_path)
    q, v, a = inputs["q"], inputs["v"], inputs["a"]
    f1, f2 = wrenches(model, torch.float64, 1), wrenches(model, torch.float64, 2)
    reference = lambda f: cu.rnea_cuda(device, q, v, a, external_forces=f).clone()  # noqa: E731
    batch = make()
    batch.upload_cuda(q=q, v=v, a=a)
    batch.upload_external_forces_cuda(f1.reshape(ROBOTS, -1))
    bound = f2.reshape(ROBOTS, -1).clone()
    batch.bind(external_forces=bound)
    assert torch.equal(cu.rnea_cuda(batch), reference(f2))
    bound.mul_(-1)  # written in place: read again
    assert torch.equal(cu.rnea_cuda(batch), reference(-f2))
    batch.unbind("external_forces")  # back to the uploaded forces
    assert torch.equal(cu.rnea_cuda(batch), reference(f1))
    batch.clear_external_forces()
    batch.bind(external_forces=bound)
    batch.unbind()  # back to none
    assert torch.equal(cu.rnea_cuda(batch), cu.rnea_cuda(device, q, v, a))
    # Wrenches overlapping another input (a): copied into the batch, still taken.
    shared = f2.flatten().clone()
    overlapping_a = shared[:ROBOTS * model.nv].view(ROBOTS, model.nv)
    got = cu.rnea_cuda(device, q, v, overlapping_a, external_forces=shared.view(ROBOTS, -1))
    want = cu.rnea_cuda(device, q, v, overlapping_a.clone(), external_forces=f2)
    assert torch.equal(got, want)
    plain = make()
    plain.upload_cuda(q=q, v=v, a=a)
    assert torch.equal(cu.rnea_cuda(device, q, v, a), cu.rnea_cuda(plain))  # none kept
    with pytest.raises(ValueError, match="external_forces"):
        cu.rnea_cuda(device, q, v, a, external_forces=f2[:, :-1])


def test_bound_contact_arrays(go2_path):
    model, device, make, inputs = go2_setup(go2_path)
    contacts = arti.ContactSet(model, [("FL_foot", arti.ContactKind.POINT),
                                       ("FR_foot", arti.ContactKind.WRENCH, arti.ReferenceFrame.LOCAL)])
    rng = np.random.default_rng(4)
    tensor = lambda *shape: torch.tensor(rng.uniform(-1, 1, shape), dtype=torch.float64, device="cuda")  # noqa: E731
    lam, dlam = tensor(ROBOTS, 9), tensor(ROBOTS, 9)
    state = {n: inputs[n] for n in ("q", "v", "tau")}

    def run(batch):
        batch.upload_tangents_cuda(dq=inputs["dq"], dv=inputs["dv"], dtau=inputs["dtau"])
        batch.upload_cotangents_cuda(a_bar=inputs["a_bar"])
        da = cu.aba_jvp_cuda(batch).clone()
        vjp = [t.clone() for t in cu.aba_vjp_cuda(batch)]
        return da, vjp

    uploaded = make()
    uploaded.upload_contacts(contacts)
    uploaded.upload_cuda(**state)
    uploaded.upload_contact_forces_cuda(lam, dlam)
    expected_da, expected_vjp = run(uploaded)
    expected_bar = uploaded.contact_force_bar_cuda().clone()

    batch = make()
    with pytest.raises(ValueError, match="upload_contacts first"):
        batch.bind(contact_forces=lam)
    batch.upload_contacts(contacts)
    bar = torch.full_like(lam, float("nan"))
    batch.bind(**state, contact_forces=lam, contact_force_tangents=dlam, contact_force_bar=bar)
    da, vjp = run(batch)
    assert torch.equal(da, expected_da)
    for got, want in zip(vjp, expected_vjp):
        assert torch.equal(got, want)
    assert torch.equal(bar, expected_bar)
    # A new set unbinds the contact arrays (their size is the set's), and only those.
    batch.upload_contacts(contacts)
    assert set(batch.bound) == {"q", "v", "tau"}
    batch.clear_contacts()
    assert set(batch.bound) == {"q", "v", "tau"}
