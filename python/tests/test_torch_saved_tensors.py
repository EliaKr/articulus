"""The tensors the torch ops' derivatives read are saved with `save_for_backward` /
`save_for_forward`: an in-place change to one of them before the backward is an error rather than a
wrong gradient, and `saved_tensors_hooks` (activation checkpointing, offloading) see them."""
import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

from test_constrained_dynamics import legged, references  # noqa: E402

R = arti.ReferenceFrame
BATCH = 4


def leaf(shape, seed):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(-1, 1, shape), dtype=torch.float64, requires_grad=True)


def state(model, seed):
    xi, joints = leaf((BATCH, 6), seed), leaf((BATCH, model.nq - 7), seed + 1)
    v, x = leaf((BATCH, model.nv), seed + 2), leaf((BATCH, model.nv), seed + 3)
    q = at.Configuration.from_blocks(model, at.SE3.exp(0.3 * xi), joints)
    return q, v, x


def contact_references(model, contacts):
    q = arti.neutral(model)
    return torch.tensor(np.tile(references(model, contacts, q, 5), (BATCH, 1)))


def raises_in_place(output):
    with pytest.raises(RuntimeError, match="inplace"):
        output.sum().backward()


def test_manifold_inputs_are_saved():
    xi, point = leaf((BATCH, 6), 0), leaf((BATCH, 3), 1)
    pose = at.SE3.exp(xi)
    moved = pose.act(point)
    point.detach().add_(1.0)    # a detached alias shares the version counter
    raises_in_place(moved)

    other = at.SE3.exp(leaf((BATCH, 6), 2))
    value = other.value
    composed = pose.compose(other)
    value.add_(0.0)
    raises_in_place(composed.carrier)


def test_constrained_outputs_and_references_are_saved():
    model, contacts = legged()
    q, v, tau = state(model, 10)
    refs = contact_references(model, contacts)
    a, lam = at.constrained_aba(model, contacts, q, v, tau, references=refs)
    lam.detach().mul_(2.0)
    raises_in_place(a)

    a, _ = at.constrained_aba(model, contacts, q, v, tau, references=refs)
    refs.add_(0.0)
    raises_in_place(a)

    v_plus, impulse = at.impulse_dynamics(model, contacts, q, v, restitution=0.1)
    impulse.detach().mul_(2.0)
    raises_in_place(v_plus)


def test_step_outputs_are_saved():
    model, contacts = legged()
    q, v, tau = state(model, 20)
    _, v_next = at.step(model, q, v, tau, 0.01)
    v_next.detach().mul_(2.0)
    raises_in_place(v_next)

    _, v_next, lam = at.constrained_step(model, contacts, q, v, tau, 0.01,
                                         references=contact_references(model, contacts))
    lam.detach().mul_(2.0)
    raises_in_place(v_next)


@pytest.mark.parametrize("reference", [R.LOCAL_WORLD_ALIGNED, R.WORLD], ids=["lwa", "world"])
def test_frame_motions_in_a_reference_are_saved(reference):
    model, _ = legged()
    q, v, _ = state(model, 30)
    frames = [model.frame_index("foot+1"), model.frame_index("foot-1")]
    velocity = at.frame_velocity(model, q, v, frames, reference=reference)
    velocity.detach().mul_(2.0)
    raises_in_place(velocity)


def test_saved_tensor_hooks_see_the_manifold_inputs():
    xi, point = leaf((BATCH, 6), 40), leaf((BATCH, 3), 41)
    packed = []

    def pack(tensor):
        packed.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        moved = at.SE3.exp(xi).act(point)
    assert any(tensor is point for tensor in packed)
    moved.sum().backward()
    assert xi.grad is not None and point.grad is not None
