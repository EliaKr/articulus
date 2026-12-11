import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

from test_constrained_dynamics import chain, legged, references  # noqa: E402
from test_torch_dynamics import build_config, leaf  # noqa: E402

S = arti.ConstraintSolver
cuda = pytest.mark.skipif(arti.cuda is None or not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]


def inputs(model, batch, device, seed=0):
    q = torch.tensor(np.stack([arti.random_configuration(model, seed=seed + i) for i in range(batch)]))
    q = q.to(device).requires_grad_()
    v, tau = (leaf((batch, model.nv), seed + 10 + i).to(device).detach().requires_grad_() for i in range(2))
    return q, v, tau


def stacked_references(model, contacts, q):
    return torch.tensor(np.stack([references(model, contacts, x, 40 + i) for i, x in enumerate(q.detach().cpu().numpy())]))


def per_robot(function, *tensors):
    arrays = [t.detach().cpu().numpy() for t in tensors]
    results = [function(*(x[i] for x in arrays)) for i in range(arrays[0].shape[0])]
    return [torch.tensor(np.stack([r[k] for r in results])) for k in range(2)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [S.RECURSIVE, S.DIRECT])
def test_values_match_scalar(device, solver):
    model, contacts = chain()
    q, v, tau = inputs(model, 5, device)
    s = arti.ConstraintSettings(solver=solver, Kp=4.0, Kd=2.0)
    refs = stacked_references(model, contacts, q)
    a, lam = at.constrained_aba(model, contacts, q, v, tau, settings=s, references=refs.to(device))
    expected = per_robot(lambda q, v, t, r: arti.constrained_aba(model, contacts, q, v, t, settings=s, references=r),
                         q, v, tau, refs)
    torch.testing.assert_close(a.cpu(), expected[0], atol=1e-9, rtol=0)
    torch.testing.assert_close(lam.cpu(), expected[1], atol=1e-9, rtol=0)
    v_plus, impulse = at.impulse_dynamics(model, contacts, q, v, restitution=0.5, settings=s)
    expected = per_robot(lambda q, v: arti.impulse_dynamics(model, contacts, q, v, restitution=0.5, settings=s), q, v)
    torch.testing.assert_close(v_plus.cpu(), expected[0], atol=1e-9, rtol=0)
    torch.testing.assert_close(impulse.cpu(), expected[1], atol=1e-9, rtol=0)


# The recursive solve's values carry roundoff of about eps / mu times their size, which central
# differences divide by their step: mu = 1e-2 and a step of 1e-5 keep that below gradcheck's
# tolerance (at the default mu = 1e-4 it is about 3e-5 with a step of 1e-6). The analytic
# derivatives do not depend on it.
def gradcheck_settings(solver, **gains):
    return arti.ConstraintSettings(solver=solver, mu=1e-2 if solver == S.RECURSIVE else None, max_iterations=200,
                                   **gains)


CHECK = dict(eps=1e-5, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [S.RECURSIVE, S.DIRECT])
def test_gradients(device, solver):
    model, contacts = chain()
    q, v, tau = inputs(model, 3, device, seed=4)
    s = gradcheck_settings(solver, Kp=4.0, Kd=2.0)
    refs = stacked_references(model, contacts, q).to(device)
    check = dict(check_forward_ad=True, **CHECK)
    assert torch.autograd.gradcheck(
        lambda q, v, t: at.constrained_aba(model, contacts, q, v, t, settings=s, references=refs), (q, v, tau), **check)
    assert torch.autograd.gradcheck(
        lambda q, v: at.impulse_dynamics(model, contacts, q, v, restitution=0.3, settings=s), (q, v), **check)
    # One output alone: the other's cotangent is zero.
    assert torch.autograd.gradcheck(
        lambda q, v, t: at.constrained_aba(model, contacts, q, v, t, settings=s)[1], (q, v, tau), **check)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [S.RECURSIVE, S.DIRECT])
def test_floating_base_configuration(device, solver):
    model, contacts = legged()
    batch = 2
    xi = leaf((batch, 6), 1).to(device).detach().requires_grad_()
    angles = [(0.3 * leaf((batch, 1), 2 + i)).to(device).detach().requires_grad_() for i in range(6)]
    v = leaf((batch, model.nv), 9).to(device).detach().requires_grad_()
    tau = leaf((batch, model.nv), 10).to(device).detach().requires_grad_()

    def dynamics(xi, *rest):
        config = build_config(model, xi, rest[:6])
        return at.constrained_aba(model, contacts, config, rest[6], rest[7], settings=gradcheck_settings(solver))

    assert torch.autograd.gradcheck(dynamics, (xi, *angles, v, tau), **CHECK)


@cuda
def test_cuda_status():
    model, contacts = chain()
    q, v, tau = inputs(model, 4, "cuda")
    batch = arti.cuda.Batch(arti.cuda.DeviceModel(model), model, 4)
    batch.upload_cuda(q=q.detach(), v=v.detach(), tau=tau.detach())
    batch.upload_contacts(contacts)
    a, lam = arti.cuda.constrained_aba_cuda(batch)
    iterations, residuals = batch.download_constraint_status()
    assert len(iterations) == 4 and max(residuals) < 1e-9
    G = arti.cuda.delassus_cuda(batch).reshape(4, contacts.force_dimension, contacts.force_dimension)
    for i in range(4):
        np.testing.assert_allclose(G[i].cpu().numpy(), arti.delassus(model, contacts, q[i].detach().cpu().numpy()),
                                   atol=1e-10)


def test_errors():
    model, contacts = chain()
    q, v, tau = inputs(model, 2, "cpu")
    with pytest.raises(ValueError, match="references must have shape"):
        at.constrained_aba(model, contacts, q, v, tau, references=torch.zeros(2, 3, dtype=torch.float64))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [S.RECURSIVE, S.DIRECT])
def test_warm_start(device, solver):
    """lambda_guess / impulse_guess are constants: the values and the gradients are the cold ones."""
    model, contacts = chain()
    q, v, tau = inputs(model, 3, device, seed=8)
    # A warm-started solve stops anywhere within the tolerance of the cold one (measured 3e-10 at
    # the default 1e-10), which central differences divide by their step: 1e-12 keeps that below
    # gradcheck's tolerance. The analytic gradients match the cold ones to 1e-10 either way.
    s = (arti.ConstraintSettings(solver=S.DIRECT, mu=0.0, tolerance=1e-12)
         if solver == S.DIRECT else gradcheck_settings(solver, tolerance=1e-12))
    a, lam = at.constrained_aba(model, contacts, q, v, tau, settings=s)
    guess = lam.detach() + 0.5
    a_warm, lam_warm = at.constrained_aba(model, contacts, q, v, tau, settings=s, lambda_guess=guess)
    torch.testing.assert_close(a_warm, a, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(lam_warm, lam, atol=1e-7, rtol=1e-7)
    check = dict(check_forward_ad=True, **CHECK)
    assert torch.autograd.gradcheck(
        lambda q, v, t: at.constrained_aba(model, contacts, q, v, t, settings=s, lambda_guess=guess), (q, v, tau),
        **check)
    v_plus, impulse = at.impulse_dynamics(model, contacts, q, v, settings=s)
    assert torch.autograd.gradcheck(
        lambda q, v: at.impulse_dynamics(model, contacts, q, v, settings=s, impulse_guess=impulse.detach()), (q, v),
        **check)
    with pytest.raises(ValueError, match="lambda_guess"):
        at.constrained_aba(model, contacts, q, v, tau, lambda_guess=guess[:, :-1])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [S.RECURSIVE, S.DIRECT])
def test_redundant_cold_and_warm_start_torch(device, solver, monkeypatch):
    """Redundant moving-range contacts with nonorthogonal 6D WORLD wrench:
    1) Cold-start backward with _KEEP_FORWARD_STATE=False matches _KEEP_FORWARD_STATE=True
       (does not treat reconstructed lam as a warm-start guess).
    2) Fixed warm-start lambda_guess passes gradcheck (reverse and forward AD)."""
    K, R = arti.ContactKind, arti.ReferenceFrame
    model = arti.Model()
    model.add_root()
    inertia = arti.Inertia(1.2, np.array([0.4, 0.05, -0.02]), np.eye(3) * 0.15)
    t0 = np.eye(4)
    t1 = np.eye(4)
    t1[:3, 3] = [0.3, 0.05, 0.0]
    b0 = model.add_body("link0", 0, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), t0, inertia)
    b1 = model.add_body("link1", b0, arti.Joint.revolute(np.array([0.0, 1.0, 0.0])), t1, inertia)
    f0 = np.eye(4)
    f0[:3, 3] = [0.25, -0.05, 0.08]
    f1 = np.eye(4)
    f1[:3, 3] = [0.25, 0.1, -0.05]
    model.add_frame("tip0", b0, f0)
    model.add_frame("tip1", b1, f1)
    contacts = arti.ContactSet(model, [
        ("tip0", K.POINT, R.LOCAL_WORLD_ALIGNED),
        ("tip1", K.WRENCH, R.WORLD),
    ])
    q, _, tau = inputs(model, 2, device, seed=19)
    # Zero velocity keeps the over-constrained 2-DoF arm (m=9 > nv=2) compatible during FD.
    v_zero = torch.zeros_like(tau)
    s = (arti.ConstraintSettings(solver=S.DIRECT, mu=0.0, tolerance=1e-12)
         if solver == S.DIRECT else gradcheck_settings(solver, tolerance=1e-12))
    check = dict(check_forward_ad=True, **CHECK)

    # 1. Cold-start backward reconstruction (_KEEP_FORWARD_STATE=False) matches kept-factor
    # backward (_KEEP_FORWARD_STATE=True) and passes gradcheck.
    a_bar = torch.randn_like(tau)
    lam_bar = torch.randn(2, contacts.force_dimension, dtype=tau.dtype, device=device)
    grads = []
    for keep in (True, False):
        monkeypatch.setattr(at, "_KEEP_FORWARD_STATE", keep)
        q_i, tau_i = (x.detach().clone().requires_grad_() for x in (q, tau))
        a, lam = at.constrained_aba(model, contacts, q_i, v_zero, tau_i, settings=s)
        ((a * a_bar).sum() + (lam * lam_bar).sum()).backward()
        grads.append((q_i.grad.clone(), tau_i.grad.clone()))
    for g_kept, g_reconstructed in zip(grads[0], grads[1]):
        torch.testing.assert_close(g_reconstructed, g_kept, atol=1e-8, rtol=1e-8)

    monkeypatch.setattr(at, "_KEEP_FORWARD_STATE", False)
    assert torch.autograd.gradcheck(
        lambda q, t: at.constrained_aba(model, contacts, q, v_zero, t, settings=s), (q, tau),
        **check)

    # 2. Warm-start with mixed range + null-space guess passes gradcheck (reverse + forward AD).
    monkeypatch.setattr(at, "_KEEP_FORWARD_STATE", True)
    guess = torch.linspace(-0.7, 0.9, 2 * contacts.force_dimension,
                           dtype=tau.dtype, device=device).reshape(2, contacts.force_dimension)
    assert torch.autograd.gradcheck(
        lambda q, t: at.constrained_aba(model, contacts, q, v_zero, t, settings=s, lambda_guess=guess),
        (q, tau), **check)


@pytest.mark.parametrize("device", ["cpu1", "cpu3", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("kind", ["chain", "legged"])
@pytest.mark.parametrize("solver", [S.RECURSIVE, S.DIRECT])
def test_backward_reuses_the_forward_factors(kind, device, solver, monkeypatch):
    # constrained_aba keeps its factors for the backward (both recursive and direct solvers), which
    # then does not solve the dynamics again: its gradients are those of the path that does, also
    # after another call reused the workspace in between, with Baumgarte terms (references on the
    # chain), external forces and a force cotangent. cpuN: the CPU on N threads.
    options = {"threads": int(device[3:])} if device.startswith("cpu") else {}
    device = "cpu" if device.startswith("cpu") else device
    model, contacts = chain() if kind == "chain" else legged()
    n = 5
    if kind == "chain":
        q0, _, _ = inputs(model, n, "cpu", seed=7)
        parts0 = [q0.detach()]
        refs = stacked_references(model, contacts, q0)
        s = arti.ConstraintSettings(solver=solver, Kp=4.0, Kd=2.0)
    else:
        parts0 = [leaf((n, 6), 1).detach()] + [(0.3 * leaf((n, 1), 2 + i)).detach() for i in range(6)]
        refs = None
        s = arti.ConstraintSettings(solver=solver, Kd=2.0)
    v0, tau0 = leaf((n, model.nv), 20).detach(), leaf((n, model.nv), 21).detach()
    wrenches = leaf((n, model.num_bodies, 6), 30).detach()
    a_bar, lambda_bar = leaf((n, model.nv), 31).detach(), leaf((n, contacts.force_dimension), 32).detach()
    parts0 = [x.to(device) for x in parts0]
    v0, tau0, wrenches, a_bar, lambda_bar = (x.to(device) for x in (v0, tau0, wrenches, a_bar, lambda_bar))
    refs = None if refs is None else refs.to(device)

    def gradients(keep):
        monkeypatch.setattr(at, "_KEEP_FORWARD_STATE", keep)
        parts = [x.clone().requires_grad_() for x in parts0]
        v, tau, forces = (x.clone().requires_grad_() for x in (v0, tau0, wrenches))
        q = parts[0] if kind == "chain" else build_config(model, parts[0], parts[1:])
        call = lambda q, v, tau, f: at.constrained_aba(  # noqa: E731
            model, contacts, q, v, tau, settings=s, references=refs, external_forces=f, **options)
        a, lam = call(q, v, tau, forces)
        call(q, v.detach() + 1, tau.detach() * 2, None)  # same workspace
        ((a * a_bar).sum() + (lam * lambda_bar).sum()).backward()
        return [a.detach(), lam.detach(), v.grad, tau.grad, forces.grad] + [x.grad for x in parts]

    calls = []
    module, name = ((at._cuda, "_constrained_aba_vjp_from_factors_cuda") if device == "cuda"
                    else (at._batch, "_constrained_aba_vjp_from_factors"))
    native = getattr(module, name)
    monkeypatch.setattr(module, name, lambda *args, **kwargs: calls.append(1) or native(*args, **kwargs))
    expected = gradients(False)
    assert not calls
    actual = gradients(True)
    assert calls
    for value, reference in zip(actual, expected):
        np.testing.assert_allclose(value.cpu().numpy(), reference.cpu().numpy(), atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [S.RECURSIVE, S.DIRECT])
def test_kept_backward_refuses_changed_parameters(device, solver):
    model, contacts = chain()
    n = 3
    workspace = at.make_workspace(model, n, device=device)
    q, v, tau = inputs(model, n, device, seed=8)
    s = arti.ConstraintSettings(solver=solver)
    a, _ = at.constrained_aba(model, contacts, q, v, tau, settings=s, workspace=workspace)
    at.upload_gravity(workspace, torch.zeros(n, 3, dtype=torch.float64, device=device))
    with pytest.raises(RuntimeError, match="parameters changed"):
        a.sum().backward()


@pytest.mark.parametrize("device", ["cpu1", "cpu3", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("kind", ["chain", "legged"])
@pytest.mark.parametrize("solver", [S.RECURSIVE, S.DIRECT])
def test_step_backward_reuses_the_forward_factors(kind, device, solver, monkeypatch):
    # constrained_step keeps its dynamics' factors as constrained_aba does: its gradients are
    # those of the path that solves again, with applied forces (on the contact set itself),
    # external forces and the cotangents of q_next, v_next and lambda.
    options = {"threads": int(device[3:])} if device.startswith("cpu") else {}
    device = "cpu" if device.startswith("cpu") else device
    model, contacts = chain() if kind == "chain" else legged()
    n = 5
    if kind == "chain":
        q0, _, _ = inputs(model, n, "cpu", seed=9)
        parts0 = [q0.detach()]
    else:
        parts0 = [leaf((n, 6), 1).detach()] + [(0.3 * leaf((n, 1), 2 + i)).detach() for i in range(6)]
    s = arti.ConstraintSettings(solver=solver, Kd=2.0)
    parts0 = [x.to(device) for x in parts0]
    v0, tau0 = leaf((n, model.nv), 40).detach().to(device), leaf((n, model.nv), 41).detach().to(device)
    wrenches = leaf((n, model.num_bodies, 6), 42).detach().to(device)
    forces0 = leaf((n, contacts.force_dimension), 43).detach().to(device)
    v_bar = leaf((n, model.nv), 44).detach().to(device)
    lambda_bar = leaf((n, contacts.force_dimension), 45).detach().to(device)

    def gradients(keep):
        monkeypatch.setattr(at, "_KEEP_FORWARD_STATE", keep)
        parts = [x.clone().requires_grad_() for x in parts0]
        v, tau, f, w = (x.clone().requires_grad_() for x in (v0, tau0, forces0, wrenches))
        q = parts[0] if kind == "chain" else build_config(model, parts[0], parts[1:])
        call = lambda q, v, tau, f, w: at.constrained_step(  # noqa: E731
            model, contacts, q, v, tau, 0.01, settings=s, external_forces=w, applied=contacts,
            applied_forces=f, **options)
        q_next, v_next, lam = call(q, v, tau, f, w)
        call(q, v.detach() + 1, tau.detach() * 2, f.detach(), None)  # same workspace
        joints = q_next if kind == "chain" else q_next.blocks()[1]
        loss = (joints * joints).sum() + (v_next * v_bar).sum() + (lam * lambda_bar).sum()
        loss.backward()
        return [joints.detach(), v_next.detach(), lam.detach(), v.grad, tau.grad, f.grad,
                w.grad] + [x.grad for x in parts]

    calls = []
    module, name = ((at._cuda, "_constrained_step_vjp_from_factors_cuda") if device == "cuda"
                    else (at._batch, "_constrained_step_vjp_from_factors"))
    native = getattr(module, name, None)
    if native is None:
        pytest.skip(f"{name} is not in this build")
    monkeypatch.setattr(module, name, lambda *args, **kwargs: calls.append(1) or native(*args, **kwargs))
    expected = gradients(False)
    assert not calls
    actual = gradients(True)
    assert calls
    for value, reference in zip(actual, expected):
        np.testing.assert_allclose(value.cpu().numpy(), reference.cpu().numpy(), atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("device", ["cpu1", "cpu3", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("kind", ["chain", "legged"])
@pytest.mark.parametrize("solver", [S.RECURSIVE, S.DIRECT])
def test_impulse_backward_reuses_the_forward_factors(kind, device, solver, monkeypatch):
    # impulse_dynamics keeps its factors as constrained_aba does: its gradients are those of the
    # path that solves again, for both outputs' cotangents, the workspace reused in between.
    options = {"threads": int(device[3:])} if device.startswith("cpu") else {}
    device = "cpu" if device.startswith("cpu") else device
    model, contacts = chain() if kind == "chain" else legged()
    n = 5
    if kind == "chain":
        q0, _, _ = inputs(model, n, "cpu", seed=11)
        parts0 = [q0.detach()]
    else:
        parts0 = [leaf((n, 6), 1).detach()] + [(0.3 * leaf((n, 1), 2 + i)).detach() for i in range(6)]
    s = arti.ConstraintSettings(solver=solver)
    parts0 = [x.to(device) for x in parts0]
    v0 = leaf((n, model.nv), 50).detach().to(device)
    v_bar = leaf((n, model.nv), 51).detach().to(device)
    impulse_bar = leaf((n, contacts.force_dimension), 52).detach().to(device)

    def gradients(keep):
        monkeypatch.setattr(at, "_KEEP_FORWARD_STATE", keep)
        parts = [x.clone().requires_grad_() for x in parts0]
        v = v0.clone().requires_grad_()
        q = parts[0] if kind == "chain" else build_config(model, parts[0], parts[1:])
        call = lambda q, v: at.impulse_dynamics(model, contacts, q, v, restitution=0.4,  # noqa: E731
                                                 settings=s, **options)
        v_plus, impulse = call(q, v)
        call(q, v.detach() + 1)  # same workspace
        ((v_plus * v_bar).sum() + (impulse * impulse_bar).sum()).backward()
        return [v_plus.detach(), impulse.detach(), v.grad] + [x.grad for x in parts]

    calls = []
    module, name = ((at._cuda, "_impulse_dynamics_vjp_from_factors_cuda") if device == "cuda"
                    else (at._batch, "_impulse_dynamics_vjp_from_factors"))
    native = getattr(module, name)
    monkeypatch.setattr(module, name, lambda *args, **kwargs: calls.append(1) or native(*args, **kwargs))
    expected = gradients(False)
    assert not calls
    actual = gradients(True)
    assert calls
    for value, reference in zip(actual, expected):
        np.testing.assert_allclose(value.cpu().numpy(), reference.cpu().numpy(), atol=1e-8, rtol=1e-8)
