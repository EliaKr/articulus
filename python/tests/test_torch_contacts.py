import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

from test_torch_dynamics import build_config, fixed_base_model, floating_base_model, leaf  # noqa: E402

K, R = arti.ContactKind, arti.ReferenceFrame
cuda = pytest.mark.skipif(arti.cuda is None or not torch.cuda.is_available(), reason="needs CUDA")


def with_contacts(model):
    tip = np.eye(4)
    tip[:3, 3] = [0.1, -0.05, 0.08]
    model.add_frame("tip", model.num_bodies - 1, tip)
    model.add_frame("middle", 2)
    contacts = arti.ContactSet(model, [
        ("tip", K.POINT), ("tip", K.WRENCH, R.WORLD), ("middle", K.POINT, R.LOCAL),
        ("middle", K.WRENCH, R.LOCAL_WORLD_ALIGNED)])
    return model, contacts


def inputs(model, contacts, batch, device, seed=0):
    tensors = [leaf((batch, model.nv), seed + i).to(device).detach().requires_grad_() for i in range(3)]
    forces = leaf((batch, contacts.force_dimension), seed + 9).to(device).detach().requires_grad_()
    return tensors, forces


def per_robot(function, *tensors):
    arrays = [t.detach().cpu().numpy() for t in tensors]
    return torch.tensor(np.stack([function(*(x[i] for x in arrays)) for i in range(arrays[0].shape[0])]))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_values_match_scalar(device):
    model, contacts = with_contacts(fixed_base_model(4))
    (q, v, a), forces = inputs(model, contacts, 5, device)
    kw = dict(contacts=contacts, contact_forces=forces)
    tau = at.rnea(model, q, v, a, **kw)
    expected = per_robot(lambda *x: arti.rnea(model, *x[:3], contacts=contacts, contact_forces=x[3]), q, v, a, forces)
    torch.testing.assert_close(tau.cpu(), expected, atol=1e-10, rtol=0)
    torch.testing.assert_close(at.aba(model, q, v, tau, **kw).cpu(), a.detach().cpu(), atol=1e-8, rtol=0)
    expected = per_robot(lambda *x: arti.contact_acceleration(model, contacts, *x), q, v, a)
    torch.testing.assert_close(at.contact_acceleration(model, contacts, q, v, a).cpu(), expected, atol=1e-10, rtol=0)
    expected = per_robot(lambda *x: arti.contact_jacobian_transpose_matvec(model, contacts, *x), q, forces)
    torch.testing.assert_close(at.contact_jacobian_transpose_matvec(model, contacts, q, forces).cpu(), expected,
                               atol=1e-10, rtol=0)
    # The plain dynamics do not keep the set.
    expected = per_robot(lambda *x: arti.rnea(model, *x), q, v, a)
    torch.testing.assert_close(at.rnea(model, q, v, a).cpu(), expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_gradients_in_every_input(device):
    model, contacts = with_contacts(fixed_base_model(4))
    (q, v, a), forces = inputs(model, contacts, 3, device, seed=4)
    check = dict(check_forward_ad=True, atol=1e-6, rtol=1e-5)
    assert torch.autograd.gradcheck(
        lambda q, v, a, f: at.rnea(model, q, v, a, contacts=contacts, contact_forces=f), (q, v, a, forces), **check)
    assert torch.autograd.gradcheck(
        lambda q, v, t, f: at.aba(model, q, v, t, contacts=contacts, contact_forces=f), (q, v, a, forces), **check)
    assert torch.autograd.gradcheck(
        lambda q, v, a: at.contact_acceleration(model, contacts, q, v, a), (q, v, a), **check)
    assert torch.autograd.gradcheck(
        lambda q, f: at.contact_jacobian_transpose_matvec(model, contacts, q, f), (q, forces), **check)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_floating_base_configuration(device):
    model, contacts = with_contacts(floating_base_model(3))
    batch = 3
    xi = leaf((batch, 6), 1).to(device).detach().requires_grad_()
    angles = [leaf((batch, 1), 2 + i).to(device).detach().requires_grad_() for i in range(3)]
    v = leaf((batch, model.nv), 7).to(device).detach().requires_grad_()
    a = leaf((batch, model.nv), 8).to(device).detach().requires_grad_()
    forces = leaf((batch, contacts.force_dimension), 9).to(device).detach().requires_grad_()

    def rnea(xi, a0, a1, a2, v, a, f):
        return at.rnea(model, build_config(model, xi, [a0, a1, a2]), v, a, contacts=contacts, contact_forces=f)

    def acceleration(xi, a0, a1, a2, v, a):
        return at.contact_acceleration(model, contacts, build_config(model, xi, [a0, a1, a2]), v, a)

    check = dict(atol=1e-6, rtol=1e-5)
    assert torch.autograd.gradcheck(rnea, (xi, *angles, v, a, forces), **check)
    assert torch.autograd.gradcheck(acceleration, (xi, *angles, v, a), **check)


def test_errors():
    model, contacts = with_contacts(fixed_base_model(4))
    (q, v, a), forces = inputs(model, contacts, 2, "cpu")
    with pytest.raises(ValueError, match="needs contacts"):
        at.rnea(model, q, v, a, contact_forces=forces)
    with pytest.raises(ValueError, match="contact_forces must have shape"):
        at.rnea(model, q, v, a, contacts=contacts, contact_forces=forces[:, 1:])
    zero = at.rnea(model, q, v, a, contacts=contacts)
    torch.testing.assert_close(zero, at.rnea(model, q, v, a))
