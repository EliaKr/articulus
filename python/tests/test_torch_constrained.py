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
    s = gradcheck_settings(solver, tolerance=1e-12)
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
