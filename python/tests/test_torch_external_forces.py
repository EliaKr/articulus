"""Body-local external forces (`external_forces=`, (batch, num_bodies, 6), moment then force) on
the articulus.torch dynamics: values against the single-robot library, gradcheck in both modes on
the CPU and on CUDA, and the CUDA batch left without them afterwards."""
import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

from test_constrained_dynamics import legged  # noqa: E402
from test_torch_constrained import gradcheck_settings  # noqa: E402
from test_torch_dynamics import leaf  # noqa: E402

S = arti.ConstraintSolver
cuda = pytest.mark.skipif(arti.cuda is None or not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]
DT = 0.01
CHECK = dict(check_forward_ad=True, eps=1e-6, atol=1e-6, rtol=1e-5)


def state(model, batch, device, seed):
    xi = (0.3 * leaf((batch, 6), seed)).to(device).detach().requires_grad_()
    joints = (0.4 * leaf((batch, model.nq - 7), seed + 1)).to(device).detach().requires_grad_()
    v = leaf((batch, model.nv), seed + 2).to(device).detach().requires_grad_()
    tau = leaf((batch, model.nv), seed + 3).to(device).detach().requires_grad_()
    wrenches = leaf((batch, model.num_bodies, 6), seed + 4).to(device).detach().requires_grad_()
    return xi, joints, v, tau, wrenches


def configuration(model, xi, joints):
    return at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)


def host(model, xi, joints):
    q = configuration(model, xi, joints).assemble()[0]
    return q.detach().cpu().numpy()


def numpy(x, i):
    return x[i].detach().cpu().numpy()


@pytest.mark.parametrize("device", DEVICES)
def test_dynamics_match_the_library(device):
    model, contacts = legged()
    xi, joints, v, tau, wrenches = state(model, 3, device, 1)
    q = configuration(model, xi, joints)
    qs = host(model, xi, joints)
    a = at.aba(model, q, v, tau, external_forces=wrenches)
    t = at.rnea(model, q, v, tau, external_forces=wrenches)
    h = at.nonlinear_effects(model, q, v, external_forces=wrenches)
    settings = arti.ConstraintSettings(solver=S.DIRECT)
    ca, lam = at.constrained_aba(model, contacts, q, v, tau, settings=settings, external_forces=wrenches)
    for i in range(3):
        f = numpy(wrenches, i)
        state_i = (qs[i], numpy(v, i), numpy(tau, i))
        np.testing.assert_allclose(numpy(a, i), arti.aba(model, *state_i, external_forces=f), atol=1e-9)
        np.testing.assert_allclose(numpy(t, i), arti.rnea(model, *state_i, external_forces=f), atol=1e-9)
        np.testing.assert_allclose(numpy(h, i), arti.nonlinear_effects(model, *state_i[:2], external_forces=f),
                                   atol=1e-9)
        expected = arti.constrained_aba(model, contacts, *state_i, settings=settings, external_forces=f)
        np.testing.assert_allclose(numpy(ca, i), expected[0], atol=1e-8)
        np.testing.assert_allclose(numpy(lam, i), expected[1], atol=1e-8)
    # The CUDA batch is shared: a later call without wrenches must not see these.
    np.testing.assert_allclose(at.aba(model, q, v, tau).detach().cpu().numpy()[0],
                               arti.aba(model, qs[0], numpy(v, 0), numpy(tau, 0)), atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("first", [True, False])
def test_dynamics_gradcheck(device, first):
    model, contacts = legged()
    leaves = state(model, 2, device, 5)
    op = at.aba if first else at.rnea

    def function(xi, joints, v, x, wrenches):
        return op(model, configuration(model, xi, joints), v, x, external_forces=wrenches)

    assert torch.autograd.gradcheck(function, leaves, **CHECK)

    def with_contacts(xi, joints, v, x, wrenches, forces):
        return op(model, configuration(model, xi, joints), v, x, external_forces=wrenches,
                  contacts=contacts, contact_forces=forces)

    forces = leaf((2, contacts.force_dimension), 9).to(device).detach().requires_grad_()
    assert torch.autograd.gradcheck(with_contacts, (*leaves, forces), **CHECK)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("solver", [S.DIRECT, S.RECURSIVE])
def test_constrained_gradcheck(device, solver):
    model, contacts = legged()
    leaves = state(model, 2, device, 11)
    settings = gradcheck_settings(solver, Kp=4.0, Kd=2.0)

    def dynamics(xi, joints, v, tau, wrenches):
        return at.constrained_aba(model, contacts, configuration(model, xi, joints), v, tau,
                                  settings=settings, external_forces=wrenches)

    assert torch.autograd.gradcheck(dynamics, leaves, **CHECK)

    def stepped(xi, joints, v, tau, wrenches):
        q_next, v_next, lam = at.constrained_step(model, contacts, configuration(model, xi, joints), v, tau,
                                                  DT, settings=settings, external_forces=wrenches)
        base, joints_next = q_next.blocks()
        return at.log6(base), joints_next, v_next, lam

    assert torch.autograd.gradcheck(stepped, leaves, **CHECK)


@pytest.mark.parametrize("device", DEVICES)
def test_step_matches_aba_and_gradcheck(device):
    model, _ = legged()
    xi, joints, v, tau, wrenches = state(model, 2, device, 17)
    q_next, v_next = at.step(model, configuration(model, xi, joints), v, tau, DT, external_forces=wrenches)
    a = at.aba(model, configuration(model, xi, joints), v, tau, external_forces=wrenches)
    np.testing.assert_allclose(v_next.detach().cpu().numpy(), (v + DT * a).detach().cpu().numpy(), atol=1e-10)

    def stepped(xi, joints, v, tau, wrenches):
        q_next, v_next = at.step(model, configuration(model, xi, joints), v, tau, DT, external_forces=wrenches)
        base, joints_next = q_next.blocks()
        return at.log6(base), joints_next, v_next

    assert torch.autograd.gradcheck(stepped, (xi, joints, v, tau, wrenches), **CHECK)


def test_shape_errors():
    model, _ = legged()
    xi, joints, v, tau, _ = state(model, 2, "cpu", 0)
    q = configuration(model, xi, joints)
    with pytest.raises(ValueError, match="external_forces must have shape"):
        at.aba(model, q, v, tau, external_forces=torch.zeros(2, 3, 6, dtype=torch.float64))
