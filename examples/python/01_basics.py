"""Basic operations: load a robot, then compute kinematics, Jacobians, center of mass and dynamics, and
check the results against each other (no reference library needed: the identities that must hold are
the tests)."""
import sys

import numpy as np

import articulus as arti
from common import Report, default_frame, load_robot, parse_args

args = parse_args("Basic Articulus operations, checked against each other.", robots=("go2", "a1", "g1", "talos", "panda"),
                  options=[("frame", str, None, "frame to query (default: a foot / end effector)"),
                           ("seed", int, 1, "random seed")])
name = args.robot
frame_name = args.frame or default_frame(name)

# Floating base: 7 configuration coordinates (quaternion w,x,y,z + position) and 6 velocity ones.
model = load_robot(name, True).model
nq, nv = model.nq, model.nv
print(f"{name}: {model.num_bodies} bodies, {model.num_frames} frames, nq={nq}, nv={nv}, "
      f"total mass {arti.total_mass(model):.3f} kg")

rng = np.random.default_rng(args.seed)
q = arti.random_configuration(model, seed=args.seed)
v = rng.uniform(-1, 1, nv)
a = rng.uniform(-1, 1, nv)
report = Report()

# ---- kinematics ----------------------------------------------------------------------------------------
frame = model.frame_index(frame_name)
bodies, frames = arti.forward_frame_kinematics(model, q)   # (num_bodies, 4, 4), (num_frames, 4, 4)
p = frames[frame][:3, 3]
print(f"frame '{frame_name}' is at ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) in the world")

# ---- dynamics: the three algorithms must agree --------------------------------------------------------
M = arti.crba(model, q)
Minv = arti.mass_matrix_inverse(model, q)
tau = arti.rnea(model, q, v, a)
bias = arti.rnea(model, q, v, np.zeros(nv))                # gravity + Coriolis
report.small(np.linalg.norm(tau - (M @ a + bias)), 1e-9, "RNEA(a) = M a + RNEA(0)  [CRBA vs RNEA]")
report.small(np.linalg.norm(arti.aba(model, q, v, tau) - a), 1e-8, "ABA(RNEA(a)) = a       [forward vs inverse dynamics]")
report.small(np.abs(M @ Minv - np.eye(nv)).max(), 1e-8, "M M^-1 = I")

# ---- Jacobians against finite differences of the kinematics --------------------------------------------
# (6, nv): rows 0-2 angular, rows 3-5 linear; LOCAL_WORLD_ALIGNED = world axes at the frame origin, so
# J v is the world-frame velocity of the frame origin.
LWA = arti.ReferenceFrame.LOCAL_WORLD_ALIGNED
J = arti.frame_jacobian(model, q, frame, LWA)
h = 1e-6
q_plus, q_minus = arti.integrate(model, q, v, h), arti.integrate(model, q, v, -h)


def frame_position(configuration):
    return arti.forward_frame_kinematics(model, configuration)[1][frame][:3, 3]


numeric = (frame_position(q_plus) - frame_position(q_minus)) / (2 * h)
report.small(np.linalg.norm(J[3:] @ v - numeric), 1e-6, "J v = d(frame position)/dt  [finite differences]")

# The Jacobian time derivative gives the frame acceleration: J a + Jdot v.
Jdot = arti.frame_jacobian_time_derivative(model, q, v, frame, LWA)
numeric_jdot = (arti.frame_jacobian(model, q_plus, frame, LWA) - arti.frame_jacobian(model, q_minus, frame, LWA)) / (2 * h)
report.small(np.linalg.norm(Jdot[3:] @ v - numeric_jdot[3:] @ v), 1e-5, "Jdot v = dJ/dt v  [finite differences]")

# ---- center of mass --------------------------------------------------------------------------------------
com, vcom, acom = arti.center_of_mass(model, q, v, a)
Jcom = arti.center_of_mass_jacobian(model, q)
print(f"center of mass ({com[0]:.3f}, {com[1]:.3f}, {com[2]:.3f}), velocity ({vcom[0]:.3f}, {vcom[1]:.3f}, {vcom[2]:.3f})")
report.small(np.linalg.norm(Jcom @ v - vcom), 1e-9, "Jcom v = COM velocity")

# ---- analytical derivatives against finite differences ---------------------------------------------------
dtau_dq, dtau_dv = arti.rnea_derivatives(model, q, v, a)
numeric_dv = np.stack([(arti.rnea(model, q, v + h * e, a) - arti.rnea(model, q, v - h * e, a)) / (2 * h)
                       for e in np.eye(nv)], axis=1)
report.small(np.abs(dtau_dv - numeric_dv).max(), 1e-5, "d tau / d v  [analytical vs finite differences]")

sys.exit(report.finish())
