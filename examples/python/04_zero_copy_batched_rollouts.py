"""A control loop on many robots at once, on the CPU, three ways: with the state converted at every call, read
in place, and in place with the whole step fused. Every step, the application computes the torques (a damping
controller, tau = -kd v), the library computes the accelerations (ABA), and the state advances by one
semi-implicit Euler step.

`articulus.batch` reads an input in place when it is a C-contiguous array of the model's dtype; anything else (a
column slice of a larger array, a transpose, another dtype) is converted with a copy at every call. Outputs are
always new arrays. The three ways give the same trajectories; they differ in how much is copied."""
import sys

import numpy as np

import articulus.batch as batch
from common import Report, load_robot, parse_args, random_states, seconds_per_call

args = parse_args("Zero-copy SIMD batches.", robots=("go2", "a1", "g1", "talos", "panda"),
                  options=[("robots", int, 1024, "number of robots in the batch"),
                           ("threads", int, 0, "threads (0 = one per physical core)"),
                           ("steps", int, 50, "steps per run"),
                           ("repetitions", int, 5, "timing repetitions")])
model = load_robot(args.robot, args.robot != "panda").model
N, nq, nv = args.robots, model.nq, model.nv
dt, kd = 1e-3, 2.0
ws = batch.BatchWorkspace(model, N, threads=args.threads)
q0, v0, _ = random_states(model, N)
print(f"{args.robot}: {N} robots, {args.steps} steps per run, threads {args.threads} (0: one per core)")


# ---- 1. converted at every call: the application keeps q and v side by side in one (N, nq + nv) array, and
# passes column slices. A slice is not C-contiguous, so every call copies it first.
def converted():
    x = np.concatenate([q0, v0], axis=1)
    q, v = x[:, :nq], x[:, nq:]                  # views into x: strided, not C-contiguous
    for _ in range(args.steps):
        tau = -kd * v
        a = batch.aba(ws, q, v, tau)             # q and v are copied into contiguous arrays first
        v += dt * a
        q[:] = batch.integrate(ws, q, v, dt)     # copied again
    return x[:, :nq].copy(), x[:, nq:].copy()


# --8<-- [start:zero_copy]
# ---- 2. read in place: separate C-contiguous float64 arrays, the layout the library uses itself.
def in_place():
    q, v = q0.copy(), v0.copy()
    for _ in range(args.steps):
        tau = -kd * v
        a = batch.aba(ws, q, v, tau)             # q, v and tau read where they are
        v += dt * a
        q = batch.integrate(ws, q, v, dt)
    return q, v


# ---- 3. in place, fused: batch.step is ABA and the Euler step in one call and one pass.
def fused():
    q, v = q0.copy(), v0.copy()
    for _ in range(args.steps):
        q, v = batch.step(ws, q, v, -kd * v, dt)
    return q, v
# --8<-- [end:zero_copy]


report = Report()
reference = in_place()
for name, run, tolerance in (("the loop on converted slices", converted, 1e-12), ("the fused step", fused, 1e-10)):
    q, v = run()
    report.small(max(np.abs(q - reference[0]).max(), np.abs(v - reference[1]).max()), tolerance,
                 f"{name} gives the trajectory of the in-place loop")
x = np.concatenate([q0, v0], axis=1)
report.check(not x[:, :nq].flags["C_CONTIGUOUS"] and q0.flags["C_CONTIGUOUS"],
             "a column slice is not C-contiguous (so it is copied); a stacked array is")

# ---- speed: microseconds per step for the whole batch ------------------------------------------------------------
times = [(name, 1e6 * seconds_per_call(args.repetitions, run) / args.steps)
         for name, run in (("1. slices, converted", converted), ("2. in place", in_place), ("3. in place, fused", fused))]
print(f"per step, {N} robots:")
for name, us in times:
    print(f"  {name:22s} {us:9.1f} us")
sys.exit(report.finish())
