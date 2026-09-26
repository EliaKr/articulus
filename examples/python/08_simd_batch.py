"""Many robots at once on the CPU with packed SIMD. A batch stores N robots with the batch as the LAST axis (q is
(nq, N), tau (nv, N), matrices (nv, nv, N)), so one SIMD register holds one coordinate of several robots and the
same algorithm runs on all of them; the arrays are used in place, without copies. Here: RNEA, CRBA, a frame
Jacobian and an ABA round trip on N random states, checked against the scalar algorithms and timed against a
scalar loop."""
import sys

import numpy as np

import articulus as arti
import articulus.batch as batch
from common import Report, default_frame, load_robot, parse_args, random_states, scalar_reference, seconds_per_call

args = parse_args("Packed-SIMD batches of robots.", robots=("go2", "a1", "g1", "talos", "panda"),
                  options=[("robots", int, 1024, "number of robots in the batch"),
                           ("threads", int, 1, "threads (0 = hardware concurrency)"),
                           ("frame", str, None, "frame whose Jacobian is computed"),
                           ("repetitions", int, 20, "timing repetitions")])
model = load_robot(args.robot, args.robot != "panda").model
N, nv = args.robots, model.nv
frame = model.frame_index(args.frame or default_frame(args.robot))

q, v, a = random_states(model, N)
ws = batch.BatchWorkspace(model, N, threads=args.threads)
print(f"{args.robot}: {N} robots, nv={nv}, {args.threads} thread(s)")

# ---- results, checked against the scalar algorithms -----------------------------------------------------
# The results are views of the workspace's own buffers (no copies): valid until the next call of the same
# algorithm on this workspace, so .copy() what has to outlive it.
tau = batch.rnea(ws, q, v, a).copy()       # (nv, N)
M = batch.crba(ws, q).copy()               # (nv, nv, N)
J = batch.frame_jacobian(ws, q, frame).copy()   # (6, nv, N), in the local frame

report = Report()
worst = 0.0
for sample in (0, N // 2, N - 1):
    tau_ref, M_ref, J_ref = scalar_reference(model, q, v, a, sample, frame)
    worst = max(worst, np.abs(tau[:, sample] - tau_ref).max(), np.abs(M[..., sample] - M_ref).max(),
                np.abs(J[..., sample] - J_ref).max())
report.small(worst, 1e-9, "RNEA, CRBA and Jacobian of 3 sample robots match the scalar algorithms")

# ABA is the inverse of RNEA: feeding the torques back must give the accelerations we started from.
report.small(np.abs(batch.aba(ws, q, v, tau) - a).max(), 1e-7, "ABA(RNEA(a)) = a for every robot")

# ---- speed: the batch against a loop of scalar calls -----------------------------------------------------
scalar_robots = min(N, 256)
scalar_workspace = arti.Workspace(model)
scalar_us = 1e6 * seconds_per_call(args.repetitions, lambda: [
    arti.rnea(model, q[:, i], v[:, i], a[:, i], workspace=scalar_workspace) for i in range(scalar_robots)]) / scalar_robots
batch_us = 1e6 * seconds_per_call(args.repetitions, lambda: batch.rnea(ws, q, v, a)) / N
aba_us = 1e6 * seconds_per_call(args.repetitions, lambda: batch.aba(ws, q, v, tau)) / N
print(f"RNEA per robot: scalar loop {scalar_us:.3f} us (with slicing and call overhead), SIMD batch {batch_us:.3f} us "
      f"({scalar_us / batch_us:.1f}x); ABA per robot: {aba_us:.3f} us")
sys.exit(report.finish())
