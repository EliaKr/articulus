"""05. Direct shooting trajectory optimization with dense `step_derivatives` (pure NumPy / Python).

Optimizes a T-step torque sequence on a fixed-base Panda arm to track a smooth 3-D sinusoidal
end-effector path (`panda_ee`) while closing the gripper from 0.04 m to 0.005 m, propagating
adjoints through the exact per-step Jacobians returned by `articulus.step_derivatives`.
Add `--viewer` to watch the optimized motion.
"""
from __future__ import annotations

import sys
import time

import numpy as np

import articulus as arti
import common


def eval_shooting(model, ee_frame, q0, v0, p_traj, grip_traj, U, dt, w_u, w_v, with_grad):
    steps, nv = U.shape
    w_p = 1000.0 / steps
    w_g = 1200.0 / steps
    q, v = q0.copy(), v0.copy()
    q_traj = [q.copy()]
    jacs = []
    dp_list = []
    u_cost = 0.5 * w_u * float(np.sum(U * U))
    track_cost = 0.0
    err_sum = 0.0
    max_ee_err = 0.0

    # --8<-- [start:forward]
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
        dp = frames[ee_frame][:3, 3] - p_traj[t]
        dp_list.append(dp)
        err = float(np.linalg.norm(dp))
        err_sum += err
        max_ee_err = max(max_ee_err, err)
        dg = float(q[7] - grip_traj[t])
        track_cost += 0.5 * w_p * float(dp @ dp) + 0.5 * w_g * dg * dg
    # --8<-- [end:forward]

    mean_ee_err = err_sum / steps
    v_norm = float(np.linalg.norm(v))
    cost = u_cost + track_cost + 0.5 * w_v * float(v @ v)
    if not with_grad:
        return cost, mean_ee_err, max_ee_err, v_norm, None, q_traj

    # --8<-- [start:backward]
    q_bar = np.zeros(nv, dtype=np.float64)
    v_bar = w_v * v
    grad = np.zeros_like(U)
    for t in range(steps - 1, -1, -1):
        qt = q_traj[t + 1]
        J_ee = arti.frame_jacobian(model, qt, ee_frame, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        q_bar = q_bar + w_p * (J_ee[3:, :].T @ dp_list[t])
        q_bar[7] += w_g * (qt[7] - grip_traj[t])
        dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau = jacs[t]
        grad[t] = w_u * U[t] + dq_dtau.T @ q_bar + dv_dtau.T @ v_bar
        q_bar, v_bar = dq_dq.T @ q_bar + dv_dq.T @ v_bar, dq_dv.T @ q_bar + dv_dv.T @ v_bar
    # --8<-- [end:backward]
    return cost, mean_ee_err, max_ee_err, v_norm, grad, q_traj


def main():
    args = common.parse_args(
        __doc__,
        robots=("panda",),
        seconds=1.25,
        dt=0.025,
        options=[("steps", int, 50, "trajectory steps"), ("iters", int, 250, "Adam iterations")],
    )
    robot = common.load_robot(args.robot, free_floating_base=False)
    display = common.Display(robot, args)
    model = robot.model.with_damping(np.array([2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 0.5]))
    nv = model.nv
    ee = model.frame_index("panda_ee")

    q0 = np.asarray(arti.neutral(model), dtype=np.float64).copy()
    q0[1], q0[3], q0[5] = -0.3, -1.8, 1.5
    q0[7] = 0.04  # start with gripper open
    v0 = np.zeros(nv, dtype=np.float64)

    p0 = arti.forward_frame_kinematics(model, q0)[1][ee][:3, 3].copy()
    s_grid = np.linspace(0.0, 1.0, args.steps)
    env = np.sin(np.pi * s_grid)
    p_traj = np.repeat(p0[None, :], args.steps, axis=0)
    p_traj[:, 0] += 0.08 * (env ** 2)
    p_traj[:, 1] += 0.18 * np.sin(2.0 * np.pi * s_grid) * env
    p_traj[:, 2] += 0.11 * (env ** 2)
    grip_traj = 0.04 - 0.035 * s_grid

    g0 = arti.rnea(model, q0, v0, v0)
    U = np.repeat(g0[None, :], args.steps, axis=0)
    w_u, w_v = 1e-5, 0.02

    print(f"05. Trajectory optimization with step_derivatives (Python, panda, T={args.steps})")
    report = common.Report()

    cost0, ee0, max_ee0, _, grad0, _ = eval_shooting(
        model, ee, q0, v0, p_traj, grip_traj, U, args.dt, w_u, w_v, True
    )
    eps = 1e-6
    max_rel = 0.0
    for t_idx, j_idx in ((0, 0), (0, 3), (args.steps // 2, 1), (args.steps - 1, 2)):
        Up, Um = U.copy(), U.copy()
        Up[t_idx, j_idx] += eps
        Um[t_idx, j_idx] -= eps
        cp, *_ = eval_shooting(model, ee, q0, v0, p_traj, grip_traj, Up, args.dt, w_u, w_v, False)
        cm, *_ = eval_shooting(model, ee, q0, v0, p_traj, grip_traj, Um, args.dt, w_u, w_v, False)
        fd = (cp - cm) / (2.0 * eps)
        max_rel = max(max_rel, abs(grad0[t_idx, j_idx] - fd) / max(abs(fd), 1e-12))
    report.check(max_rel < 1e-4, f"step_derivatives adjoint gradient matches FD (max rel err = {max_rel:.2e})")

    t_start = time.perf_counter()
    m_adam = np.zeros_like(U)
    v_adam = np.zeros_like(U)
    beta1, beta2, eps_a = 0.9, 0.999, 1e-8
    print(f"iter   0: cost = {cost0:.5f}, mean_ee_err = {ee0 * 100:.2f} cm, max_ee_err = {max_ee0 * 100:.2f} cm")
    last = (cost0, ee0, max_ee0, 0.0, grad0, None)
    for it in range(1, args.iters + 1):
        last = eval_shooting(model, ee, q0, v0, p_traj, grip_traj, U, args.dt, w_u, w_v, True)
        g = np.clip(last[4], -200.0, 200.0)
        m_adam = beta1 * m_adam + (1.0 - beta1) * g
        v_adam = beta2 * v_adam + (1.0 - beta2) * (g * g)
        cos_s = 0.5 * (1.0 + np.cos(np.pi * it / args.iters))
        lr_step = np.full_like(U, 0.04 + 0.65 * cos_s)
        lr_step[:, 7:] = 0.002 + 0.015 * cos_s
        U -= lr_step * (m_adam / (1.0 - beta1 ** it)) / (np.sqrt(v_adam / (1.0 - beta2 ** it)) + eps_a)
        if it in (args.iters // 2, args.iters):
            print(f"iter {it:3d}: cost = {last[0]:.5f}, mean_ee_err = {last[1] * 100:.2f} cm, max_ee_err = {last[2] * 100:.2f} cm")
    elapsed_ms = (time.perf_counter() - t_start) * 1e3

    for t, qt in enumerate(last[5]):
        display.show(t * args.dt, np.clip(qt, model.lower_q_limits, model.upper_q_limits))

    report.small(last[1], 1.5e-2, "mean sinusoidal end-effector tracking error [m]")
    report.check(last[0] < 0.05 * cost0, f"reduced trajectory cost {cost0:.5f} -> {last[0]:.5f} in {elapsed_ms:.1f} ms")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
