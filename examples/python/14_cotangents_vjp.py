"""Reverse-mode VJPs: given a cotangent on a dynamics output, get the cotangent on every input in
one O(N_b) pass, without ever assembling a Jacobian -- the building block of differentiable
simulation / trajectory optimization, where a scalar loss's gradient needs to flow back through
RNEA/ABA/the mass matrix. Each one is checked the way a machine-learning gradient check works:
against a central finite difference of the loss itself (or, for mass_matvec_vjp/inverse_mass_matvec_vjp, which have
no natural scalar loss, against the adjoint identity ybar.dy = qbar.dq + xbar.dx with a
finite-differenced dy)."""
import sys

import numpy as np

import articulus as arti
from common import Report, load_robot, parse_args

args = parse_args("Reverse-mode VJPs: backprop a loss through the dynamics, no dense Jacobian.",
                  robots=("panda",), options=[("seed", int, 1, "random seed")])
robot = load_robot(args.robot, False)   # fixed base: nq == nv, plain vector perturbations
model = robot.model
nq, nv = model.nq, model.nv

rng = np.random.default_rng(args.seed)
q = arti.random_configuration(model, seed=args.seed)
v, a = rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv)
x = rng.uniform(-1, 1, nv)
y_bar, z_bar = rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv)

workspace = arti.Workspace(model)
report = Report()
h = 1e-6

# ---- aba_vjp: backprop a tracking loss through the forward dynamics ------------------------
tau = arti.rnea(model, q, v, a, workspace=workspace)   # a physically consistent tau
a_target = np.zeros(nv)   # the loss wants zero acceleration (a "come to rest" objective)


def tracking_loss(qi, vi, taui):
    aba_a = arti.aba(model, qi, vi, taui, workspace=workspace)
    error = aba_a - a_target
    return 0.5 * float(error @ error)


aba_a = arti.aba(model, q, v, tau, workspace=workspace)
a_bar = aba_a - a_target   # dL/da
_, tau_bar, q_bar, v_bar = arti.aba_vjp(model, q, v, tau, a_bar, workspace=workspace)

grad_tau_fd = np.array([(tracking_loss(q, v, tau + h * e) - tracking_loss(q, v, tau - h * e)) / (2 * h)
                        for e in np.eye(nv)])
grad_v_fd = np.array([(tracking_loss(q, v + h * e, tau) - tracking_loss(q, v - h * e, tau)) / (2 * h)
                      for e in np.eye(nv)])
grad_q_fd = np.array([(tracking_loss(arti.integrate(model, q, e, h), v, tau)
                       - tracking_loss(arti.integrate(model, q, e, -h), v, tau)) / (2 * h)
                      for e in np.eye(nv)])
report.small(float(np.linalg.norm(tau_bar - grad_tau_fd)), 1e-5,
             "aba_vjp's tau_bar = dL/dtau  [finite-difference gradient check]")
report.small(float(np.linalg.norm(v_bar - grad_v_fd)), 1e-5,
             "aba_vjp's v_bar = dL/dv  [finite-difference gradient check]")
report.small(float(np.linalg.norm(q_bar - grad_q_fd)), 1e-4,
             "aba_vjp's q_bar = dL/dq  [finite-difference gradient check]")

# ---- rnea_vjp: backprop an effort-regularization loss through inverse dynamics --------------
def effort_loss(qi, vi, ai):
    taui = arti.rnea(model, qi, vi, ai, workspace=workspace)
    return 0.5 * float(taui @ taui)


tau_bar_seed = tau   # dL/dtau = tau for L = 1/2 |tau|^2
_, q_bar2, v_bar2, a_bar2 = arti.rnea_vjp(model, q, v, a, tau_bar_seed, workspace=workspace)

grad_a_fd = np.array([(effort_loss(q, v, a + h * e) - effort_loss(q, v, a - h * e)) / (2 * h)
                      for e in np.eye(nv)])
grad_v2_fd = np.array([(effort_loss(q, v + h * e, a) - effort_loss(q, v - h * e, a)) / (2 * h)
                       for e in np.eye(nv)])
grad_q2_fd = np.array([(effort_loss(arti.integrate(model, q, e, h), v, a)
                        - effort_loss(arti.integrate(model, q, e, -h), v, a)) / (2 * h)
                       for e in np.eye(nv)])
report.small(float(np.linalg.norm(a_bar2 - grad_a_fd)), 1e-5,
             "rnea_vjp's a_bar = dL/da  [finite-difference gradient check]")
report.small(float(np.linalg.norm(v_bar2 - grad_v2_fd)), 1e-5,
             "rnea_vjp's v_bar = dL/dv  [finite-difference gradient check]")
report.small(float(np.linalg.norm(q_bar2 - grad_q2_fd)), 1e-4,
             "rnea_vjp's q_bar = dL/dq  [finite-difference gradient check]")

# ---- mass_matvec_vjp / inverse_mass_matvec_vjp: no scalar loss to check against, so verify the adjoint identity
# ybar.dy = qbar.dq + xbar.dx directly, with dy from a finite difference.
dq, dx = rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv)
q_plus, q_minus = arti.integrate(model, q, dq, h), arti.integrate(model, q, dq, -h)
x_plus, x_minus = x + h * dx, x - h * dx

y, q_bar3, x_bar3 = arti.mass_matvec_vjp(model, q, x, y_bar, workspace=workspace)
y_plus = arti.crba(model, q_plus, workspace=workspace) @ x_plus
y_minus = arti.crba(model, q_minus, workspace=workspace) @ x_minus
dy_fd = (y_plus - y_minus) / (2 * h)
report.small(float(y_bar @ dy_fd - (q_bar3 @ dq + x_bar3 @ dx)), 1e-4,
             "mass_matvec_vjp adjoint identity: ybar.dy = qbar.dq + xbar.dx  [finite-differenced dy]")

z, q_bar4, x_bar4 = arti.inverse_mass_matvec_vjp(model, q, x, z_bar, workspace=workspace)
z_plus = arti.inverse_mass_matrix(model, q_plus, workspace=workspace) @ x_plus
z_minus = arti.inverse_mass_matrix(model, q_minus, workspace=workspace) @ x_minus
dz_fd = (z_plus - z_minus) / (2 * h)
report.small(float(z_bar @ dz_fd - (q_bar4 @ dq + x_bar4 @ dx)), 1e-4,
             "inverse_mass_matvec_vjp adjoint identity: zbar.dz = qbar.dq + xbar.dx  [finite-differenced dz]")

sys.exit(report.finish())
