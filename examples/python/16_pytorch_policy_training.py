"""Training a neural-network policy through the dynamics: a small MLP outputs a torque
correction on top of RNEA gravity compensation and fixed joint damping (the same `g(q) - Kd*v`
structure as example 06's gravity compensation, so the rollout is stable before the policy learns
anything); the correction is applied through `aba` and a semi-implicit Euler step, repeated for a
short rollout, and a position-tracking loss at the end of the rollout is backpropagated -- through
every `aba`/`rnea` call in the unrolled graph -- into the policy's weights with ordinary
`loss.backward()` and `torch.optim.Adam`. This is the same
`articulus.torch` machinery example 15 introduces (the autograd carrier, `at.aba`/`at.rnea`), used
the way a learned controller or a differentiable-simulation training loop actually would: as one
differentiable layer inside a longer computation graph, not as the whole graph. Python-only and
optional, like example 15 (PyTorch is not a dependency of the rest of Articulus)."""
import gc
import sys

import numpy as np

from common import Report, load_robot, parse_args

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    print("PyTorch is not installed (pip install torch): skipping this example.")
    sys.exit(0)

import articulus as arti
import articulus.torch as at


def main():
    args = parse_args("Train a torque-correction policy through aba/rnea with PyTorch.",
                      robots=("panda",),
                      options=[("seed", int, 1, "random seed"),
                               ("batch", int, 8, "independent rollouts trained on at once"),
                               ("rollout-steps", int, 20, "dynamics steps per rollout"),
                               ("dt", float, 0.01, "integration time step [s]"),
                               ("epochs", int, 200, "Adam epochs, one rollout each"),
                               ("lr", float, 2e-3, "Adam learning rate"),
                               ("max-torque", float, 2.0, "correction torque limit per joint [N m]"),
                               ("damping", float, 6.0, "fixed joint damping alongside the learned correction")])
    robot = load_robot(args.robot, False)   # fixed base: nq == nv, q is a plain (batch, nv) tensor
    model = robot.model
    nv = model.nv
    hidden = 64

    torch.manual_seed(args.seed)
    report = Report()

    def random_states(seed):
        q = np.stack([arti.random_configuration(model, seed=seed + i) for i in range(args.batch)])
        return torch.tensor(q, dtype=torch.float64)

    q_target = random_states(1000)   # one fixed target per batch row; the policy must reach it
                                     # from a different, randomly drawn start every epoch (below)
    zero_v = torch.zeros(args.batch, nv, dtype=torch.float64)
    zero_tau = torch.zeros(args.batch, nv, dtype=torch.float64)

    # ---- the policy: (position error, velocity) -> a small torque correction on top of gravity -
    # A plain function of its weights (rather than an nn.Module) so the same code path is used
    # both for training (weights are nn.Parameters) and for the gradcheck below (weights are the
    # tensors gradcheck itself perturbs) -- the two must share one graph-building function, or
    # gradcheck would only be checking a copy that the real forward pass never uses.
    def policy_forward(weights, q, v):
        w1, b1, w2, b2 = weights
        h = torch.tanh(F.linear(torch.cat([q - q_target, v], dim=-1), w1, b1))
        return args.max_torque * torch.tanh(F.linear(h, w2, b2))

    def init_weights():
        return [
            torch.nn.Parameter(0.3 * torch.randn(hidden, 2 * nv, dtype=torch.float64)),
            torch.nn.Parameter(torch.zeros(hidden, dtype=torch.float64)),
            torch.nn.Parameter(0.01 * torch.randn(nv, hidden, dtype=torch.float64)),
            torch.nn.Parameter(torch.zeros(nv, dtype=torch.float64)),
        ]

    weights = init_weights()
    optimizer = torch.optim.Adam(weights, lr=args.lr)

    def rollout(weights, q, v, steps, track_gradient):
        """Simulate `steps` steps of tau = g(q) + policy(q, v), backpropagatable end to end
        through every aba/rnea call when track_gradient is True (False only for the no-grad
        held-out check)."""
        tracking_loss = torch.zeros((), dtype=torch.float64)
        effort = torch.zeros((), dtype=torch.float64)
        context = torch.enable_grad() if track_gradient else torch.no_grad()
        with context:
            for _ in range(steps):
                gravity = at.rnea(model, q, zero_v, zero_tau)    # g(q) = RNEA(q, 0, 0)
                correction = policy_forward(weights, q, v)
                a = at.aba(model, q, v, gravity - args.damping * v + correction)
                v = v + args.dt * a                              # semi-implicit Euler
                q = q + args.dt * v
                tracking_loss = tracking_loss + (q - q_target).square().sum(dim=-1).mean()
                effort = effort + correction.square().sum(dim=-1).mean()
        return tracking_loss / steps, effort / steps, q, v

    # ---- the gradient loss.backward() computes matches a finite difference of the loss, over ---
    # ---- a short rollout (same methodology as example 15 and example 14's aba_vjp check) --------
    def short_rollout_loss(*gradcheck_weights):
        q0, v0 = random_states(2000), torch.zeros(args.batch, nv, dtype=torch.float64)
        loss, _, _, _ = rollout(list(gradcheck_weights), q0, v0, steps=3, track_gradient=True)
        return loss

    gradcheck_weights = tuple(w.detach().clone().requires_grad_(True) for w in init_weights())
    gradcheck_ok = torch.autograd.gradcheck(short_rollout_loss, gradcheck_weights, eps=1e-6, atol=1e-4,
                                            raise_exception=False)
    report.check(gradcheck_ok,
                 "loss.backward() through a 3-step aba/rnea rollout matches a finite difference  "
                 "[torch.autograd.gradcheck]")

    # ---- train the policy: each epoch rolls out from a freshly sampled start toward the same ----
    # ---- fixed target, so the policy must learn a feedback law, not memorize one trajectory -----
    losses = []
    for epoch in range(args.epochs):
        q0, v0 = random_states(3000 + epoch), torch.zeros(args.batch, nv, dtype=torch.float64)
        optimizer.zero_grad()
        tracking_loss, effort, _, _ = rollout(weights, q0, v0, args.rollout_steps, track_gradient=True)
        loss = tracking_loss + 1e-3 * effort
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, max_norm=10.0)
        optimizer.step()
        losses.append(float(tracking_loss.detach()))
        if epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:4d}  mean tracking loss over rollout: {losses[-1]:.6g}")

    initial_loss, final_loss = float(np.mean(losses[:5])), float(np.mean(losses[-5:]))
    print(f"tracking loss (mean |q - q_target|^2 over the rollout): {initial_loss:.6g} -> {final_loss:.6g}")
    report.check(final_loss < initial_loss * 0.5,
                 f"training reduces the tracking loss on freshly sampled starts "
                 f"({initial_loss:.3g} -> {final_loss:.3g})")

    # ---- held-out check: a batch of starts never used during training ---------------------------
    q0, v0 = random_states(999999), torch.zeros(args.batch, nv, dtype=torch.float64)
    held_out_loss, _, _, _ = rollout(weights, q0, v0, args.rollout_steps, track_gradient=False)
    report.small(float(held_out_loss), final_loss * 3.0 + 1e-6,
                 "held-out starts reach a similar tracking loss (no overfitting to the training draws)")

    return report.finish()


# Everything that creates a Model/Workspace/Batch lives inside main(), not at module scope: once
# main() returns, those locals drop to zero refcount immediately (while the extension modules are
# still fully alive to destroy them normally), rather than surviving to interpreter shutdown, whose
# module-teardown order is unspecified and can otherwise trip nanobind's own leak check with a
# "leaked ... instances!" warning that is not an actual memory leak (see docs/guides/pytorch.md,
# "Differentiable dynamics (PyTorch)"). gc.collect() sweeps up anything still held only via a
# reference cycle (e.g. an autograd graph referencing its own saved context).
status = main()
gc.collect()
sys.exit(status)
