"""Analytical derivatives used for something, not just checked against finite differences in
isolation. Three phases, all at the SAME found configuration:
  1. Newton-Raphson, using rnea_derivatives' dtau_dq as the Jacobian, solves for the configuration
     q* at which gravity exactly balances a constant commanded torque (g(q*) = tau_cmd,
     g(q) = RNEA(q, 0, 0)) -- no simulation, no finite differences.
  2. aba_derivatives' (ddq_dq, ddq_dv, ddq_dtau) linearize the forward dynamics about
     (q*, 0, tau_cmd); the linear model's predicted acceleration after a small (dq, dv, dtau) is
     checked against nonlinear ABA at two step sizes, showing the O(h^2) error of dropping the
     linearization's own higher-order terms.
  3. ddq_dtau (from aba_derivatives) and inverse_mass_matrix' Minv are the same quantity by two
     different fused recursions; M Minv = I closes the loop back to CRBA's own dense M."""
import sys

import numpy as np

import articulus as arti
from common import Report, load_robot, parse_args

args = parse_args("Analytical derivatives used to solve for and linearize about an equilibrium.",
                  robots=("panda",), options=[("seed", int, 1, "random seed for the perturbation direction")])
robot = load_robot(args.robot, False)
model = robot.model
nq, nv = model.nq, model.nv

workspace = arti.Workspace(model)
zero = np.zeros(nv)

# ---- 1. Newton-Raphson for the gravity/torque equilibrium -----------------------------------
q = arti.neutral(model)
q[1] = -0.5   # start away from the equilibrium
q[3] = -2.0
tau_cmd = np.zeros(nv)
tau_cmd[1] = 0.5   # a constant commanded shoulder torque, not just zero gravity hold

iterations = 0
max_iterations, tolerance, damping = 50, 1e-12, 1e-6
for iterations in range(max_iterations):
    g = arti.rnea(model, q, zero, zero, workspace=workspace)
    residual = tau_cmd - g
    if np.linalg.norm(residual) < tolerance:
        break
    # dtau_dq at v = a = 0 is exactly d(g)/dq; square Gauss-Newton normal equations
    # (J^T J + damping^2 I) delta = J^T residual give the plain Newton step delta = J^-1 residual
    # for invertible J, without requiring a general (non-symmetric) linear solve.
    J, _ = arti.rnea_derivatives(model, q, zero, zero, workspace=workspace)
    delta = np.linalg.solve(J.T @ J + damping**2 * np.eye(nv), J.T @ residual)
    q = arti.integrate(model, q, delta, 1.0)

g = arti.rnea(model, q, zero, zero, workspace=workspace)
equilibrium_residual = float(np.linalg.norm(tau_cmd - g))
print(f"{args.robot}: equilibrium found in {iterations} Newton iterations, "
      f"residual {equilibrium_residual:.3e}")

report = Report()
report.small(equilibrium_residual, 1e-9, "g(q*) = tau_cmd  [Newton-Raphson on dtau_dq, quadratic convergence]")
report.check(iterations < 15, "converged in fewer than 15 iterations (quadratic convergence)")

# ---- 2. aba_derivatives: linearize the forward dynamics about (q*, 0, tau_cmd) --------------
ddq_dq, ddq_dv, ddq_dtau, a_star = arti.aba_derivatives(model, q, zero, tau_cmd, workspace=workspace)
report.small(float(np.linalg.norm(a_star)), 1e-9, "ABA(q*, 0, tau_cmd) = 0  [that is what 'equilibrium' means]")

rng = np.random.default_rng(args.seed)
dq, dv, dtau = rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv)


def linearized_prediction_error(h):
    predicted = h * (ddq_dq @ dq + ddq_dv @ dv + ddq_dtau @ dtau)
    q_perturbed = arti.integrate(model, q, dq, h)
    actual = arti.aba(model, q_perturbed, h * dv, tau_cmd + h * dtau, workspace=workspace)
    return float(np.linalg.norm(actual - predicted))


h = 5e-3
error_h, error_2h = linearized_prediction_error(h), linearized_prediction_error(2 * h)
print(f"linearized prediction error: h={h:g} -> {error_h:.3e}, h={2*h:g} -> {error_2h:.3e} "
      f"(ratio {error_2h / error_h:.2f}, expect ~4 for a quadratic error term)")
report.small(error_h, 1e-3, "linearized a prediction error at h")
report.check(2.5 < error_2h / error_h < 6.0, "doubling the step roughly quadruples the error (O(h^2), not O(h))")

# ---- 3. ddq_dtau and inverse_mass_matrix agree; both invert CRBA's own M -----------------------
Minv = arti.inverse_mass_matrix(model, q)
report.small(float(np.linalg.norm(ddq_dtau - Minv)), 1e-9,
             "aba_derivatives' ddq_dtau = inverse_mass_matrix' Minv  [same quantity, two recursions]")
M = arti.crba(model, q)
report.small(float(np.max(np.abs(M @ Minv - np.eye(nv)))), 1e-8, "M M^-1 = I  [CRBA vs inverse_mass_matrix]")

sys.exit(report.finish())
