"""05. Direct shooting trajectory optimization with dense `step_derivatives` (pure NumPy / Python).

Optimizes a T-step torque sequence on a fixed-base Panda arm to reach a target end-effector
position with near-zero terminal velocity, propagating adjoints through the exact per-step
Jacobians returned by `articulus.step_derivatives`. Add `--viewer` to watch the optimized motion.
"""
from __future__ import annotations

import sys
import time

import numpy as np

import articulus as arti
import common


def eval_shooting(model, ee_frame, q0, v0, p_target, U, dt, w_u, w_v, with_grad):
    steps, nv = U.shape
    q, v = q0.copy(), v0.copy()
    q_traj = [q.copy()]
    jacs = []
    u_cost = 0.5 * w_u * float(np.sum(U * U))

    for t in range(steps):
        if not with_grad:
            q, v = arti.step(model, q, v, U[t], dt)
        else:
            dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, q, v = arti.step_derivatives(
                model, q, v, U[t], dt
            )
            jacs.append((dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau))
        q_traj.append(q.copy())

    _, frames = arti.forward_frame_kinematics(model, q)
    dp = frames[ee_frame][:3, 3] - p_target
    w_p = 200.0
    ee_err = float(np.linalg.norm(dp))
    v_norm = float(np.linalg.norm(v))
    cost = u_cost + 0.5 * w_p * float(dp @ dp) + 0.5 * w_v * float(v @ v)
    if not with_grad:
        return cost, ee_err, v_norm, None, q_traj

    J_ee = arti.frame_jacobian(model, q, ee_frame, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    q_bar = w_p * (J_ee[3:, :].T @ dp)
    v_bar = w_v * v
    grad = np.zeros_like(U)
    for t in range(steps - 1, -1, -1):
        dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau = jacs[t]
        grad[t] = w_u * U[t] + dq_dtau.T @ q_bar + dv_dtau.T @ v_bar
        q_bar, v_bar = dq_dq.T @ q_bar + dv_dq.T @ v_bar, dq_dv.T @ q_bar + dv_dv.T @ v_bar
    return cost, ee_err, v_norm, grad, q_traj


def main():
    args = common.parse_args(
        __doc__,
        robots=("panda",),
        seconds=0.5,
        dt=0.02,
        options=[("steps", int, 25, "trajectory steps"), ("iters", int, 100, "Adam iterations")],
    )
    robot = common.load_robot(args.robot, free_floating_base=False)
    display = common.Display(robot, args)
    model = robot.model
    nv = model.nv
    ee = model.frame_index("panda_ee")

    q0 = np.asarray(arti.neutral(model), dtype=np.float64).copy()
    q0[1], q0[3], q0[5] = -0.3, -1.8, 1.5
    v0 = np.zeros(nv, dtype=np.float64)
    p_target = arti.forward_frame_kinematics(model, q0)[1][ee][:3, 3] + np.array([0.10, 0.12, -0.05])

    g0 = arti.rnea(model, q0, v0, v0)
    U = np.repeat(g0[None, :], args.steps, axis=0)
    w_u, w_v = 1e-4, 0.2

    print(f"05. Trajectory optimization with step_derivatives (Python, panda, T={args.steps})")
    report = common.Report()

    cost0, ee0, v0_n, grad0, _ = eval_shooting(model, ee, q0, v0, p_target, U, args.dt, w_u, w_v, True)
    eps = 1e-6
    max_rel = 0.0
    for t_idx, j_idx in ((0, 0), (0, 3), (args.steps // 2, 1), (args.steps - 1, 2)):
        Up, Um = U.copy(), U.copy()
        Up[t_idx, j_idx] += eps
        Um[t_idx, j_idx] -= eps
        cp, *_ = eval_shooting(model, ee, q0, v0, p_target, Up, args.dt, w_u, w_v, False)
        cm, *_ = eval_shooting(model, ee, q0, v0, p_target, Um, args.dt, w_u, w_v, False)
        fd = (cp - cm) / (2.0 * eps)
        max_rel = max(max_rel, abs(grad0[t_idx, j_idx] - fd) / max(abs(fd), 1e-12))
    report.check(max_rel < 1e-4, f"step_derivatives adjoint gradient matches FD (max rel err = {max_rel:.2e})")

    t_start = time.perf_counter()
    m_adam = np.zeros_like(U)
    v_adam = np.zeros_like(U)
    lr, beta1, beta2, eps_a = 1.5, 0.9, 0.999, 1e-8
    print(f"iter  0: cost = {cost0:.5f}, ee_err = {ee0 * 100:.2f} cm, ||v_T|| = {v0_n:.3f}")
    last = (cost0, ee0, v0_n, grad0, None)
    for it in range(1, args.iters + 1):
        last = eval_shooting(model, ee, q0, v0, p_target, U, args.dt, w_u, w_v, True)
        g = last[3]
        m_adam = beta1 * m_adam + (1.0 - beta1) * g
        v_adam = beta2 * v_adam + (1.0 - beta2) * (g * g)
        U -= lr * (m_adam / (1.0 - beta1 ** it)) / (np.sqrt(v_adam / (1.0 - beta2 ** it)) + eps_a)
        if it in (args.iters // 2, args.iters):
            print(f"iter {it:2d}: cost = {last[0]:.5f}, ee_err = {last[1] * 100:.2f} cm, ||v_T|| = {last[2]:.3f}")
    elapsed_ms = (time.perf_counter() - t_start) * 1e3

    for t, qt in enumerate(last[4]):
        display.show(t * args.dt, qt)

    report.small(last[1], 1e-2, "terminal end-effector position error [m]")
    report.check(last[0] < 0.25 * cost0, f"reduced trajectory cost {cost0:.5f} -> {last[0]:.5f} in {elapsed_ms:.1f} ms")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
