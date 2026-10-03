"""Forward-mode JVPs: one directional derivative, computed directly in O(N_b), without ever
assembling the dense nv x nv Jacobian/mass-matrix the dense derivatives would need. A single
random direction dx plays three different roles below -- JVPs don't care what you call the
direction, only that it is a vector in the tangent space:
  rnea_jvp:  dx is the acceleration tangent da
  crba_mvp:  dx is the input vector x of y = M(q) x
  aba_jvp:   dx is the torque tangent dtau
  crba_jvp:  dx is the input vector x of y = M(q)^-1 x
A floating base (go2/a1) is used on purpose: dq uses the same right, body-local tangent layout as
v, so it has length nv even though nq != nv for the floating joint."""
import sys

import numpy as np

import articulus as arti
from common import Report, load_robot, parse_args

args = parse_args("Forward-mode JVPs: one directional derivative, no dense Jacobian.",
                  robots=("go2", "a1"), options=[("seed", int, 1, "random seed")])
robot = load_robot(args.robot, True)   # floating base: nq = nv + 1
model = robot.model
nq, nv = model.nq, model.nv
print(f"{args.robot}: nq={nq}, nv={nv} (floating base: nq = nv + 1)")

rng = np.random.default_rng(args.seed)
q = arti.random_configuration(model, seed=args.seed)
v, a = rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv)
dq, dv, dx = rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv), rng.uniform(-1, 1, nv)

workspace = arti.Workspace(model)
report = Report()
h = 1e-6

# ---- rnea_jvp: tau and its directional derivative along (dq, dv, da = dx) -------------------
tau, dtau = arti.rnea_jvp(model, q, v, a, dq, dv, dx, workspace=workspace)
report.small(float(np.linalg.norm(tau - arti.rnea(model, q, v, a, workspace=workspace))), 1e-12,
             "rnea_jvp's tau = RNEA(q, v, a)")

q_plus, q_minus = arti.integrate(model, q, dq, h), arti.integrate(model, q, dq, -h)
v_plus, v_minus = v + h * dv, v - h * dv
a_plus, a_minus = a + h * dx, a - h * dx
tau_plus = arti.rnea(model, q_plus, v_plus, a_plus, workspace=workspace)
tau_minus = arti.rnea(model, q_minus, v_minus, a_minus, workspace=workspace)
dtau_fd = (tau_plus - tau_minus) / (2 * h)
report.small(float(np.linalg.norm(dtau - dtau_fd)), 1e-5,
             "rnea_jvp's dtau along (dq, dv, da)  [vs. finite differences of RNEA]")

# ---- crba_mvp: M(q) . x, with x = dx, never assembling M ------------------------------------
Mx = arti.crba_mvp(model, q, dx, workspace=workspace)
M = arti.crba(model, q, workspace=workspace)
report.small(float(np.linalg.norm(Mx - M @ dx)), 1e-9, "crba_mvp(q, x) = M(q) @ x  [vs. dense CRBA + matvec]")

# ---- aba_jvp: qddot and its directional derivative along (dq, dv, dtau = dx) -----------------
tau_consistent = arti.rnea(model, q, v, a, workspace=workspace)   # physically consistent with a
qddot, dqddot = arti.aba_jvp(model, q, v, tau_consistent, dq, dv, dx, workspace=workspace)
report.small(float(np.linalg.norm(qddot - a)), 1e-8, "aba_jvp's qddot = ABA(q, v, RNEA(q, v, a)) = a")

tau_plus2, tau_minus2 = tau_consistent + h * dx, tau_consistent - h * dx
qddot_plus = arti.aba(model, q_plus, v_plus, tau_plus2, workspace=workspace)
qddot_minus = arti.aba(model, q_minus, v_minus, tau_minus2, workspace=workspace)
dqddot_fd = (qddot_plus - qddot_minus) / (2 * h)
report.small(float(np.linalg.norm(dqddot - dqddot_fd)), 1e-4,
             "aba_jvp's dqddot along (dq, dv, dtau)  [vs. finite differences of ABA]")

# ---- crba_jvp: M(q)^-1 . x, with x = dx, never assembling Minv ------------------------------
Minv_x = arti.crba_jvp(model, q, dx, workspace=workspace)
Minv = arti.crba_derivatives(model, q, workspace=workspace)
report.small(float(np.linalg.norm(Minv_x - Minv @ dx)), 1e-8,
             "crba_jvp(q, x) = M(q)^-1 @ x  [vs. crba_derivatives + matvec]")

sys.exit(report.finish())
