"""articulus.torch.step and constrained_step: one autograd node each, against the composition of
the existing ops (values and gradients), gradcheck in both modes, with contacts and external
forces."""
import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

from test_constrained_dynamics import chain, legged  # noqa: E402
from test_torch_constrained import gradcheck_settings  # noqa: E402
from test_torch_dynamics import leaf  # noqa: E402

K, R = arti.ContactKind, arti.ReferenceFrame
S = arti.ConstraintSolver
cuda = pytest.mark.skipif(arti.cuda is None or not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]
DT = 0.01
CHECK = dict(eps=1e-6, atol=1e-6, rtol=1e-5)


def floating_state(model, batch, device, seed=0):
    """(base SE3, joints, v, tau, xi): the base is exp(xi), a leaf the gradients reach."""
    xi = (0.3 * leaf((batch, 6), seed)).to(device).detach().requires_grad_()
    joints = (0.4 * leaf((batch, model.nq - 7), seed + 1)).to(device).detach().requires_grad_()
    v = leaf((batch, model.nv), seed + 2).to(device).detach().requires_grad_()
    tau = leaf((batch, model.nv), seed + 3).to(device).detach().requires_grad_()
    return xi, joints, v, tau


def given_forces(model):
    """External forces: a wrench at the left foot (Local) and a point force at the right one."""
    return arti.ContactSet(model, [("foot+1", K.WRENCH, R.LOCAL), ("foot-1", K.POINT, R.LOCAL_WORLD_ALIGNED)])


def composed_step(model, q, v, tau, contacts=None, forces=None):
    """The step from aba, the SE(3) integrate and the joint update."""
    base, joints = q.blocks()
    a = at.aba(model, q, v, tau, contacts=contacts, contact_forces=forces)
    v_next = v + DT * a
    return at.Configuration.from_blocks(model, base.integrate(DT * v_next[:, :6]),
                                        joints + DT * v_next[:, 6:]), v_next


def composed_constrained_step(model, contacts, q, v, tau, settings, external=None, forces=None):
    base, joints = q.blocks()
    if external is not None:
        tau = tau + at.contact_jacobian_transpose_matvec(model, external, q, forces)
    a, lam = at.constrained_aba(model, contacts, q, v, tau, settings=settings)
    v_next = v + DT * a
    return (at.Configuration.from_blocks(model, base.integrate(DT * v_next[:, :6]),
                                         joints + DT * v_next[:, 6:]), v_next, lam)


def readout(q_next, v_next, *rest):
    """Tensors that depend on every output: the base's log (its carrier's numbers are not its
    value), the joints, v_next and any forces."""
    base, joints = q_next.blocks()
    return (at.log6(base), joints, v_next, *rest)


def assert_same_values_and_gradients(fused, composed, leaves, seed):
    weights = None
    results = []
    for function in (fused, composed):
        outputs = function(*leaves)
        if weights is None:
            weights = [leaf(tuple(out.shape), seed + k).to(out.device).detach() for k, out in enumerate(outputs)]
        loss = sum((out * weight).sum() for out, weight in zip(outputs, weights))
        results.append((outputs, torch.autograd.grad(loss, leaves, allow_unused=True)))
    (out_a, grad_a), (out_b, grad_b) = results
    for a, b in zip(out_a, out_b):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-9)
    for a, b in zip(grad_a, grad_b):
        if a is None or b is None:
            assert a is None and b is None
        else:
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("with_forces", [False, True])
def test_step_matches_composition(device, with_forces):
    model, _ = legged()
    contacts = given_forces(model) if with_forces else None
    xi, joints, v, tau = floating_state(model, 3, device)
    forces = (leaf((3, contacts.force_dimension), 7).to(device).detach().requires_grad_()
              if with_forces else None)
    leaves = (xi, joints, v, tau) + ((forces,) if with_forces else ())

    def run(step_of):
        def function(xi, joints, v, tau, forces=None):
            q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
            return readout(*step_of(model, q, v, tau, contacts, forces))
        return function

    fused = run(lambda model, q, v, tau, c, f: at.step(model, q, v, tau, DT, contacts=c, contact_forces=f))
    assert_same_values_and_gradients(fused, run(composed_step), leaves, 20)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("with_forces", [False, True])
def test_step_backward_reuses_the_forward_factorization(device, with_forces, monkeypatch):
    # The backward of step starts from the factorization its forward's ABA kept (no second
    # ABA): its gradients are those of the path that runs ABA again, also after another step
    # reused the workspace in between.
    kept = {"cpu": (at._batch, "_step_vjp_from_factors"),
            "cuda": (at._cuda, "_step_vjp_from_factors_cuda")}[device]
    model, _ = legged()
    contacts = given_forces(model) if with_forces else None

    def gradients(keep):
        monkeypatch.setattr(at, "_KEEP_FORWARD_STATE", keep)
        xi, joints, v, tau = floating_state(model, 5, device, seed=4)
        forces = (leaf((5, contacts.force_dimension), 9).to(device).detach().requires_grad_()
                  if with_forces else None)
        leaves = (xi, joints, v, tau) + ((forces,) if with_forces else ())
        q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
        outputs = readout(*at.step(model, q, v, tau, DT, contacts=contacts, contact_forces=forces))
        at.step(model, at.Configuration.from_blocks(model, at.SE3.exp(xi.detach() + 0.5),
                                                    joints.detach() + 0.5),
                v.detach(), tau.detach() * 2, DT, contacts=contacts,
                contact_forces=None if forces is None else forces.detach())  # same workspace
        loss = sum((out * leaf(tuple(out.shape), 40 + k).to(device)).sum()
                   for k, out in enumerate(outputs))
        return list(outputs) + list(torch.autograd.grad(loss, leaves))

    calls = []
    module, name = kept
    native = getattr(module, name)
    monkeypatch.setattr(module, name,
                        lambda *args, **kwargs: calls.append(1) or native(*args, **kwargs))
    expected = gradients(False)
    assert not calls
    actual = gradients(True)
    assert calls
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, atol=1e-11, rtol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [S.DIRECT, S.RECURSIVE])
@pytest.mark.parametrize("with_external", [False, True])
def test_constrained_step_matches_composition(device, solver, with_external):
    model, contacts = legged()
    external = given_forces(model) if with_external else None
    settings = arti.ConstraintSettings(solver=solver)
    xi, joints, v, tau = floating_state(model, 3, device, seed=3)
    forces = (leaf((3, external.force_dimension), 8).to(device).detach().requires_grad_()
              if with_external else None)
    leaves = (xi, joints, v, tau) + ((forces,) if with_external else ())

    def fused(xi, joints, v, tau, forces=None):
        q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
        return readout(*at.constrained_step(model, contacts, q, v, tau, DT, settings=settings,
                                            applied=external, applied_forces=forces))

    def composed(xi, joints, v, tau, forces=None):
        q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
        return readout(*composed_constrained_step(model, contacts, q, v, tau, settings, external, forces))

    assert_same_values_and_gradients(fused, composed, leaves, 30)


@pytest.mark.parametrize("device", DEVICES)
def test_step_gradcheck(device):
    # A fixed base: q is a plain tensor, q_next too.
    model, _ = chain()
    q = torch.tensor(np.stack([arti.random_configuration(model, seed=i) for i in range(3)])).to(device)
    q = q.requires_grad_()
    v, tau = (leaf((3, model.nv), 5 + i).to(device).detach().requires_grad_() for i in range(2))
    check = dict(check_forward_ad=True, **CHECK)
    assert torch.autograd.gradcheck(lambda q, v, t: at.step(model, q, v, t, DT), (q, v, tau), **check)
    # A floating base with given forces, every output.
    model, _ = legged()
    contacts = given_forces(model)
    xi, joints, v, tau = floating_state(model, 2, device, seed=6)
    forces = leaf((2, contacts.force_dimension), 9).to(device).detach().requires_grad_()

    def floating(xi, joints, v, tau, forces):
        q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
        return readout(*at.step(model, q, v, tau, DT, contacts=contacts, contact_forces=forces))

    assert torch.autograd.gradcheck(floating, (xi, joints, v, tau, forces), **check)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [S.DIRECT, S.RECURSIVE])
def test_constrained_step_gradcheck(device, solver):
    model, contacts = legged()
    external = given_forces(model)
    settings = gradcheck_settings(solver, Kp=4.0, Kd=2.0)
    xi, joints, v, tau = floating_state(model, 2, device, seed=11)
    forces = leaf((2, external.force_dimension), 12).to(device).detach().requires_grad_()

    def function(xi, joints, v, tau, forces):
        q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
        return readout(*at.constrained_step(model, contacts, q, v, tau, DT, settings=settings,
                                            applied=external, applied_forces=forces))

    assert torch.autograd.gradcheck(function, (xi, joints, v, tau, forces), check_forward_ad=True,
                                    eps=1e-5, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_rollout_of_steps(device):
    """Ten steps: the state feeds back through q_next's blocks, and a loss on every step's q and
    v differentiates through all of them as the composition does."""
    model, _ = legged()
    xi, joints, v0, _ = floating_state(model, 2, device, seed=14)
    u = (0.1 * leaf((10, 2, model.nv), 15)).to(device).detach().requires_grad_()

    def rollout(step_of):
        def function(xi, joints, v0, u):
            q, v, loss = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints), v0, 0.0
            for k in range(u.shape[0]):
                q, v = step_of(model, q, v, u[k])
                base, joints_k = q.blocks()
                loss = loss + at.log6(base).square().sum() + joints_k.square().sum() + v.square().sum()
            return (loss,)
        return function

    fused = rollout(lambda model, q, v, tau: at.step(model, q, v, tau, DT))
    composed = rollout(lambda model, q, v, tau: composed_step(model, q, v, tau))
    assert_same_values_and_gradients(fused, composed, (xi, joints, v0, u), 40)


def test_errors():
    model, contacts = legged()
    xi, joints, v, tau = floating_state(model, 2, "cpu")
    q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
    with pytest.raises(ValueError, match="contact_forces needs contacts"):
        at.step(model, q, v, tau, DT, contact_forces=torch.zeros(2, 3, dtype=torch.float64))
    with pytest.raises(ValueError, match="applied_forces needs applied"):
        at.constrained_step(model, contacts, q, v, tau, DT, applied_forces=torch.zeros(2, 3, dtype=torch.float64))
    with pytest.raises(ValueError, match="dt must be finite"):
        at.step(model, q, v, tau, float("nan"))
    with pytest.raises(ValueError, match="contact_forces must have shape"):
        at.step(model, q, v, tau, DT, contacts=given_forces(model), contact_forces=torch.zeros(2, 1, dtype=torch.float64))


@cuda
@pytest.mark.parametrize("constrained", [False, True])
def test_raw_cuda_bindings_match_batch(constrained):
    """arti.cuda's step bindings against articulus.batch's, with the batch's own contact set."""
    import articulus.batch as B
    model, contacts = legged()
    n = 5
    rng = np.random.default_rng(3)
    q = np.stack([arti.random_configuration(model, seed=i) for i in range(n)])
    v, tau, dq, dv, dtau, qb, vb = (rng.uniform(-1, 1, (n, model.nv)) for _ in range(7))
    lb = rng.uniform(-1, 1, (n, contacts.force_dimension))
    settings = arti.ConstraintSettings(solver=S.DIRECT)
    ws = B.BatchWorkspace(model, n, threads=1)
    batch = arti.cuda.Batch(arti.cuda.DeviceModel(model), model, n, 0)
    T = lambda x: torch.tensor(x, device="cuda")  # noqa: E731

    def upload():
        batch.upload_cuda(q=T(q), v=T(v), tau=T(tau))
        batch.upload_tangents_cuda(dq=T(dq), dv=T(dv), dtau=T(dtau))

    if constrained:
        batch.upload_contacts(contacts)
        upload()
        expected = B.constrained_step(ws, contacts, q, v, tau, DT, settings=settings)[:3]
        actual = arti.cuda.constrained_step_cuda(batch, DT, settings=settings)
        jvp = B.constrained_step_jvp(ws, contacts, q, v, tau, dq, dv, dtau, DT, settings=settings)[3:6]
        actual_jvp = arti.cuda.constrained_step_jvp_cuda(batch, DT, settings=settings)[3:]
        vjp = B.constrained_step_vjp(ws, contacts, q, v, tau, DT, expected[1], q_next_bar=qb,
                                                  v_next_bar=vb, lambda_bar=lb, settings=settings)[1:4]
        upload()
        actual_vjp = arti.cuda.constrained_step_vjp_cuda(batch, DT, T(expected[1]), q_next_bar=T(qb), v_next_bar=T(vb),
                                                         lambda_bar=T(lb), settings=settings)[1:]
    else:
        upload()
        expected = B.step(ws, q, v, tau, DT)
        actual = arti.cuda.step_cuda(batch, DT)
        jvp = B.step_jvp(ws, q, v, tau, dq, dv, dtau, DT)[2:]
        actual_jvp = arti.cuda.step_jvp_cuda(batch, DT)[2:]
        vjp = B.step_vjp(ws, q, v, tau, DT, expected[1], q_next_bar=qb, v_next_bar=vb)
        upload()
        actual_vjp = arti.cuda.step_vjp_cuda(batch, DT, T(expected[1]), q_next_bar=T(qb), v_next_bar=T(vb))
    for a, b in zip((*actual, *actual_jvp, *actual_vjp), (*expected, *jvp, *vjp)):
        np.testing.assert_allclose(a.cpu().numpy(), b, atol=1e-10, rtol=1e-9)


@cuda
def test_step_rollout_captures_in_a_cuda_graph():
    model, _ = legged()
    options = dict(dtype=torch.float64, device="cuda")
    xi, joints, v, _ = floating_state(model, 4, "cuda", seed=21)
    base = at.SE3.exp(xi.detach())
    joints, v = joints.detach(), v.detach()
    u = (0.1 * leaf((5, 4, model.nv), 22)).to(**options).detach()

    def rollout(base, joints, v, u):
        u = u.requires_grad_(True)
        q, loss = at.Configuration.from_blocks(model, base, joints), 0.0
        for k in range(u.shape[0]):
            q, v = at.step(model, q, v, u[k], DT)
            loss = loss + q.blocks()[1].square().sum() + v.square().sum()
        (grad,) = torch.autograd.grad(loss, u)
        return loss.detach(), grad

    expected = rollout(base, joints, v, u)
    graphed = at.cuda_graph(rollout, base, joints, v, u)
    actual = graphed(base, joints, v, u)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-9)


@cuda
def test_cuda_graph_takes_configurations_and_keeps_requires_grad():
    """A Configuration argument is an input of the graph like a tensor (not a constant fixed at
    capture), and an argument that requires grad gives an input that does, which a
    torch.autograd.grad inside the graph differentiates with respect to."""
    model, _ = legged()

    def state(seed):
        xi, joints, v, tau = floating_state(model, 4, "cuda", seed=seed)
        q = at.Configuration.from_blocks(model, at.SE3.exp(xi.detach()), joints.detach())
        return q, v.detach(), tau

    def accelerations(q, v, tau):
        a = at.aba(model, q, v, tau)
        (tau_bar,) = torch.autograd.grad(a.square().sum(), tau)
        return a.detach(), tau_bar

    graphed = at.cuda_graph(accelerations, *state(31))
    for seed in (32, 33):
        arguments = state(seed)
        for got, want in zip(graphed(*arguments), accelerations(*arguments)):
            torch.testing.assert_close(got, want, atol=1e-10, rtol=1e-9)
