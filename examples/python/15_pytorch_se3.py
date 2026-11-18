"""Differentiable SE(3) poses with PyTorch (`articulus.torch`): fit two unknown poses a, b by
gradient descent so that their composition a @ b matches a target pose, through the
six-dimensional log6 residual -- end to end with ordinary `loss.backward()`, with no quaternion
ever carrying a gradient (see docs/guides/pytorch.md, "Differentiable SE(3) poses (PyTorch)", and the
SE(3)-derivative sections of docs/articulus_math.pdf). A second part does the same for `aba`/`rnea` on a model with
a floating (SE3) base, a ball (SO3) joint and a planar (SE2) joint, via `at.Configuration` --
checked the same way, with `torch.autograd.gradcheck`. This is Python-only: PyTorch is an
optional dependency the rest of Articulus does not need, so this example prints a message and
exits 0 if it is not installed, the same way 09_cuda_batch does for a missing CUDA device."""
import argparse
import sys

import numpy as np

from common import Report

try:
    import torch
except ImportError:
    print("PyTorch is not installed (pip install torch): skipping this example.")
    sys.exit(0)

import articulus as arti
import articulus.torch as at

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--batch", type=int, default=4, help="number of independent pose pairs fitted at once")
parser.add_argument("--steps", type=int, default=400, help="gradient descent steps")
parser.add_argument("--lr", type=float, default=0.2, help="Adam learning rate")
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
torch.manual_seed(args.seed)
report = Report()


def leaf(shape):
    return torch.tensor(rng.uniform(-1, 1, shape), dtype=torch.float64, requires_grad=True)


# ---- the gradient loss.backward() computes matches a finite difference of the loss ------------
# (the same methodology example 14 uses for the dynamics' own VJPs -- torch.autograd.gradcheck is
# exactly that check, applied here to the PyTorch layer built on top of articulus.manifold's
# analytic SE(3) JVPs/VJPs.)
target = at.SE3.from_value(at.SE3.exp(leaf((args.batch, 6))).compose(at.SE3.exp(leaf((args.batch, 6)))).value.detach())


def loss(xi_a, xi_b):
    pose = at.SE3.exp(xi_a).compose(at.SE3.exp(xi_b))
    return at.log6(pose, target).square().sum()


gradcheck_ok = torch.autograd.gradcheck(loss, (leaf((args.batch, 6)), leaf((args.batch, 6))),
                                        eps=1e-6, atol=1e-4, raise_exception=False)
report.check(gradcheck_ok,
             "loss.backward() matches a finite difference of the loss  [torch.autograd.gradcheck]")

# ---- fit a, b by gradient descent so that a @ b matches a target pose seen only through -------
# ---- its composition (xi_a, xi_b start at zero: far from the ground truth that produced it) ---
xi_a = torch.zeros(args.batch, 6, dtype=torch.float64, requires_grad=True)
xi_b = torch.zeros(args.batch, 6, dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.Adam([xi_a, xi_b], lr=args.lr)

initial_loss = None
for _ in range(args.steps):
    optimizer.zero_grad()
    pose = at.SE3.exp(xi_a).compose(at.SE3.exp(xi_b))
    loss = at.log6(pose, target).square().sum()
    if initial_loss is None:
        initial_loss = float(loss.detach())
    loss.backward()
    optimizer.step()
final_loss = float(loss.detach())

print(f"fitting loss over {args.steps} Adam steps: {initial_loss:.6g} -> {final_loss:.6g}")
report.check(final_loss < initial_loss * 1e-8,
             f"gradient descent through SE3.exp/compose/log6 converges ({initial_loss:.3g} -> {final_loss:.3g})")
report.small(final_loss, 1e-8, "fitted composition a @ b matches the target pose  [log6 residual^2]")

# The fitted pose should also act on points the same way the (otherwise unseen) target does.
points = torch.tensor(rng.uniform(-1, 1, (args.batch, 3)), dtype=torch.float64)
with torch.no_grad():
    fitted = at.SE3.exp(xi_a).compose(at.SE3.exp(xi_b))
    moved_fitted, moved_target = fitted.act(points), target.act(points)
report.small(float((moved_fitted - moved_target).abs().max()), 1e-3,
             "the fitted pose acts on points the same way the target pose does")

# ---- Part 2: aba/rnea through a Configuration, with SE3/SO3/SE2/revolute joints ----------------
# `Configuration` auto-wraps each body's q-block by its joint kind (`model.joint_kinds`): an SE3
# for the floating base, an SO3 for the ball joint, an SE2 for the planar one, and a plain tensor
# for the revolute hinge -- callers never slice q by hand (see docs/guides/pytorch.md, "Differentiable
# dynamics (PyTorch)"). Gradients flow from aba's/rnea's output straight back into xi_base,
# xi_ball, xi_planar and angle, through the same carrier mechanism Part 1 used for SE3 alone.
model = arti.Model()
base = model.add_free_floating_base("base", arti.Inertia(2.0, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
link_inertia = arti.Inertia(0.5, np.array([0.05, 0, 0]), np.eye(3) * 0.01)
model.add_body("ball", base, arti.Joint.so3(), np.eye(4), link_inertia)
model.add_body("planar", base, arti.Joint.se2(), np.eye(4), link_inertia)
model.add_body("hinge", base, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), np.eye(4), link_inertia)


def build_dynamics_config(xi_base, xi_ball, xi_planar, angle):
    config = at.Configuration(model)
    config[1] = at.SE3.exp(xi_base)
    config[2] = at.SO3.exp(xi_ball)
    config[3] = at.SE2.exp(xi_planar)
    config[4] = angle
    return config


def dynamics_args():
    return (leaf((args.batch, 6)), leaf((args.batch, 3)), leaf((args.batch, 3)), leaf((args.batch, 1)),
            leaf((args.batch, model.nv)), leaf((args.batch, model.nv)))


def aba_loss(xi_base, xi_ball, xi_planar, angle, v, tau):
    return at.aba(model, build_dynamics_config(xi_base, xi_ball, xi_planar, angle), v, tau)


def rnea_loss(xi_base, xi_ball, xi_planar, angle, v, a):
    return at.rnea(model, build_dynamics_config(xi_base, xi_ball, xi_planar, angle), v, a)


aba_gradcheck_ok = torch.autograd.gradcheck(aba_loss, dynamics_args(), eps=1e-6, atol=1e-4,
                                            raise_exception=False)
report.check(aba_gradcheck_ok,
             "aba through Configuration (SE3+SO3+SE2+revolute) matches a finite difference  "
             "[torch.autograd.gradcheck]")

rnea_gradcheck_ok = torch.autograd.gradcheck(rnea_loss, dynamics_args(), eps=1e-6, atol=1e-4,
                                             raise_exception=False)
report.check(rnea_gradcheck_ok,
             "rnea through Configuration (SE3+SO3+SE2+revolute) matches a finite difference  "
             "[torch.autograd.gradcheck]")

sys.exit(report.finish())
