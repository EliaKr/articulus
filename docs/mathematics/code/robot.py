"""Readable robot algorithms for the Mathematics lessons. Requires only NumPy.

These are independent teaching implementations: fixed bases, one revolute
joint about each body's local z axis, any parent-before-child tree. SI units,
angles in radians, angular components first. No Articulus import is needed.
"""

from dataclasses import dataclass

import numpy as np


# --8<-- [start:pendulum]
def pendulum_torque(q, acceleration, mass=1.0, length=1.0, gravity=9.81):
    inertia_at_joint = mass * length**2 / 3.0
    gravity_torque = mass * gravity * length / 2.0 * np.cos(q)
    return inertia_at_joint * acceleration + gravity_torque
# --8<-- [end:pendulum]


# --8<-- [start:planar_fk]
def planar_tip(q, lengths=(1.0, 1.0)):
    q1, q2 = q
    l1, l2 = lengths
    return np.array([
        l1 * np.cos(q1) + l2 * np.cos(q1 + q2),
        l1 * np.sin(q1) + l2 * np.sin(q1 + q2),
    ])
# --8<-- [end:planar_fk]


# --8<-- [start:planar_jacobian]
def planar_jacobian(q, lengths=(1.0, 1.0)):
    q1, q2 = q
    l1, l2 = lengths
    return np.array([
        [-l1 * np.sin(q1) - l2 * np.sin(q1 + q2), -l2 * np.sin(q1 + q2)],
        [ l1 * np.cos(q1) + l2 * np.cos(q1 + q2),  l2 * np.cos(q1 + q2)],
    ])
# --8<-- [end:planar_jacobian]


# --8<-- [start:rotation]
def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
# --8<-- [end:rotation]


# --8<-- [start:skew]
def skew(x):
    a, b, c = x
    return np.array([[0.0, -c, b], [c, 0.0, -a], [-b, a, 0.0]])
# --8<-- [end:skew]


# --8<-- [start:spatial]
def motion_cross(v):
    """Matrix of (V ×): motion_cross(V) @ W is the motion cross product."""
    angular, linear = v[:3], v[3:]
    zero = np.zeros((3, 3))
    return np.block([[skew(angular), zero], [skew(linear), skew(angular)]])


def force_cross(v):
    """Matrix of (V ×*): force_cross(V) @ F is the force cross product."""
    return -motion_cross(v).T


def adjoint(rotation, translation):
    """Ad_T for T mapping source point coordinates to destination coordinates."""
    zero = np.zeros((3, 3))
    return np.block([[rotation, zero], [skew(translation) @ rotation, rotation]])


def motion_transform(rotation, translation):
    # Stored pose maps child to parent. Its inverse T maps parent to child.
    E = rotation.T
    return adjoint(E, -E @ translation)


def spatial_inertia(mass, com, inertia_com):
    C = skew(com)
    return np.block([
        [inertia_com + mass * C @ C.T, mass * C],
        [-mass * C, mass * np.eye(3)],
    ])
# --8<-- [end:spatial]


# --8<-- [start:model]
S = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])


@dataclass
class Model:
    parent: list
    placement_rotation: list
    placement_translation: list
    inertia: list


def two_link_arm():
    rod = spatial_inertia(1.0, np.array([0.5, 0.0, 0.0]), np.diag([0.0, 1/12, 1/12]))
    return Model(
        parent=[-1, 0],
        placement_rotation=[np.eye(3), np.eye(3)],
        placement_translation=[np.zeros(3), np.array([1.0, 0.0, 0.0])],
        inertia=[rod.copy(), rod.copy()],
    )


def transforms(model, q):
    """Ad[i] = Ad_{T_i}, with T_i mapping parent coordinates to link i."""
    return [motion_transform(R @ rotation_z(angle), r)
            for R, r, angle in zip(model.placement_rotation, model.placement_translation, q)]
# --8<-- [end:model]


# --8<-- [start:rnea]
def rnea(model, q, speed, acceleration, gravity=(0.0, -9.81, 0.0)):
    n = len(model.parent)
    Ad = transforms(model, q)
    velocity = np.zeros((n, 6))
    spatial_acceleration = np.zeros((n, 6))
    force = np.zeros((n, 6))
    root_acceleration = np.r_[np.zeros(3), -np.asarray(gravity)]

    for i, parent in enumerate(model.parent):
        vp = np.zeros(6) if parent == -1 else velocity[parent]
        ap = root_acceleration if parent == -1 else spatial_acceleration[parent]
        joint_velocity = S * speed[i]
        velocity[i] = Ad[i] @ vp + joint_velocity
        spatial_acceleration[i] = (Ad[i] @ ap + S * acceleration[i]
                                   + motion_cross(velocity[i]) @ joint_velocity)
        I = model.inertia[i]
        force[i] = I @ spatial_acceleration[i] + force_cross(velocity[i]) @ (I @ velocity[i])

    torque = np.zeros(n)
    for i in reversed(range(n)):
        torque[i] = S @ force[i]
        parent = model.parent[i]
        if parent != -1:
            force[parent] += Ad[i].T @ force[i]
    return torque
# --8<-- [end:rnea]


# --8<-- [start:mass_columns]
def mass_matrix_columns(model, q):
    n = len(q)
    zero = np.zeros(n)
    bias = rnea(model, q, zero, zero)
    columns = []
    for direction in np.eye(n):
        columns.append(rnea(model, q, zero, direction) - bias)
    return np.column_stack(columns)


def forward_dynamics_dense(model, q, speed, torque):
    M = mass_matrix_columns(model, q)
    bias = rnea(model, q, speed, np.zeros(len(q)))
    return np.linalg.solve(M, torque - bias)
# --8<-- [end:mass_columns]


# --8<-- [start:crba]
def crba(model, q):
    n = len(q)
    Ad = transforms(model, q)
    composite = [I.copy() for I in model.inertia]
    M = np.zeros((n, n))
    for i in reversed(range(n)):
        f = composite[i] @ S
        M[i, i] = S @ f
        j = i
        while model.parent[j] != -1:
            f = Ad[j].T @ f
            j = model.parent[j]
            M[i, j] = M[j, i] = S @ f
        parent = model.parent[i]
        if parent != -1:
            composite[parent] += Ad[i].T @ composite[i] @ Ad[i]
    return M
# --8<-- [end:crba]


# --8<-- [start:aba]
# --8<-- [start:aba_prepare]
def aba(model, q, speed, torque, gravity=(0.0, -9.81, 0.0)):
    n = len(q)
    Ad = transforms(model, q)
    velocity = np.zeros((n, 6))
    gamma = np.zeros((n, 6))
    IA = [I.copy() for I in model.inertia]
    bias_force = np.zeros((n, 6))
    U = np.zeros((n, 6))
    d, u = np.zeros(n), np.zeros(n)

    for i, parent in enumerate(model.parent):
        vp = np.zeros(6) if parent == -1 else velocity[parent]
        vj = S * speed[i]
        velocity[i] = Ad[i] @ vp + vj
        gamma[i] = motion_cross(velocity[i]) @ vj
        bias_force[i] = force_cross(velocity[i]) @ (IA[i] @ velocity[i])
    # --8<-- [end:aba_prepare]

    # --8<-- [start:aba_eliminate]
    for i in reversed(range(n)):
        U[i] = IA[i] @ S
        d[i] = S @ U[i]
        u[i] = torque[i] - S @ bias_force[i]
        reduced_I = IA[i] - np.outer(U[i], U[i]) / d[i]
        reduced_bias = bias_force[i] + reduced_I @ gamma[i] + U[i] * (u[i] / d[i])
        parent = model.parent[i]
        if parent != -1:
            IA[parent] += Ad[i].T @ reduced_I @ Ad[i]
            bias_force[parent] += Ad[i].T @ reduced_bias
    # --8<-- [end:aba_eliminate]

    # --8<-- [start:aba_recover]
    spatial_acceleration = np.zeros((n, 6))
    acceleration = np.zeros(n)
    root_acceleration = np.r_[np.zeros(3), -np.asarray(gravity)]
    for i, parent in enumerate(model.parent):
        ap = root_acceleration if parent == -1 else spatial_acceleration[parent]
        before_joint = Ad[i] @ ap + gamma[i]
        acceleration[i] = (u[i] - U[i] @ before_joint) / d[i]
        spatial_acceleration[i] = before_joint + S * acceleration[i]
    return acceleration
    # --8<-- [end:aba_recover]
# --8<-- [end:aba]


# --8<-- [start:transform_direction]
def transform_direction(Ad, dq):
    # For this revolute joint, differentiating Rz(q).T gives -skew(z) @ Rz(q).T.
    return -motion_cross(S) @ Ad * dq
# --8<-- [end:transform_direction]


# --8<-- [start:rnea_jvp]
def rnea_jvp(model, q, speed, acceleration, dq, dv, da, gravity=(0.0, -9.81, 0.0)):
    n = len(q)
    Ad = transforms(model, q)
    v, a, f = np.zeros((n, 6)), np.zeros((n, 6)), np.zeros((n, 6))
    dot_v, dot_a, dot_f = np.zeros((n, 6)), np.zeros((n, 6)), np.zeros((n, 6))
    dot_Ad = [transform_direction(Ad[i], dq[i]) for i in range(n)]
    root = np.r_[np.zeros(3), -np.asarray(gravity)]
    for i, parent in enumerate(model.parent):
        vp = np.zeros(6) if parent == -1 else v[parent]
        ap = root if parent == -1 else a[parent]
        dvp = np.zeros(6) if parent == -1 else dot_v[parent]
        dap = np.zeros(6) if parent == -1 else dot_a[parent]
        vj, dot_vj = S * speed[i], S * dv[i]
        v[i] = Ad[i] @ vp + vj
        dot_v[i] = dot_Ad[i] @ vp + Ad[i] @ dvp + dot_vj
        a[i] = Ad[i] @ ap + S * acceleration[i] + motion_cross(v[i]) @ vj
        dot_a[i] = (dot_Ad[i] @ ap + Ad[i] @ dap + S * da[i]
                    + motion_cross(dot_v[i]) @ vj + motion_cross(v[i]) @ dot_vj)
        I = model.inertia[i]
        f[i] = I @ a[i] + force_cross(v[i]) @ (I @ v[i])
        dot_f[i] = (I @ dot_a[i] + force_cross(dot_v[i]) @ (I @ v[i])
                    + force_cross(v[i]) @ (I @ dot_v[i]))
    result = np.zeros(n)
    for i in reversed(range(n)):
        result[i] = S @ dot_f[i]
        parent = model.parent[i]
        if parent != -1:
            dot_f[parent] += dot_Ad[i].T @ f[i] + Ad[i].T @ dot_f[i]
            f[parent] += Ad[i].T @ f[i]
    return result
# --8<-- [end:rnea_jvp]


# --8<-- [start:local_bias_jacobian]
def local_bias_jacobian(v, I):
    columns = []
    for e in np.eye(6):
        columns.append(force_cross(e) @ (I @ v) + force_cross(v) @ (I @ e))
    return np.column_stack(columns)
# --8<-- [end:local_bias_jacobian]


# --8<-- [start:rnea_vjp]
# --8<-- [start:vjp_primal]
def rnea_vjp(model, q, speed, acceleration, seed, gravity=(0.0, -9.81, 0.0)):
    n = len(q)
    Ad = transforms(model, q)
    dAd = [transform_direction(Adi, 1.0) for Adi in Ad]
    v, a, f = np.zeros((n, 6)), np.zeros((n, 6)), np.zeros((n, 6))
    root = np.r_[np.zeros(3), -np.asarray(gravity)]
    for i, parent in enumerate(model.parent):
        vp = np.zeros(6) if parent == -1 else v[parent]
        ap = root if parent == -1 else a[parent]
        v[i] = Ad[i] @ vp + S * speed[i]
        a[i] = Ad[i] @ ap + S * acceleration[i] + motion_cross(v[i]) @ (S * speed[i])
        f[i] = model.inertia[i] @ a[i] + force_cross(v[i]) @ (model.inertia[i] @ v[i])
    for i in reversed(range(n)):
        parent = model.parent[i]
        if parent != -1:
            f[parent] += Ad[i].T @ f[i]
    # --8<-- [end:vjp_primal]

    # --8<-- [start:vjp_force]
    q_bar, speed_bar, acceleration_bar = np.zeros(n), np.zeros(n), np.zeros(n)
    f_bar = np.array([S * value for value in seed])
    v_bar, a_bar = np.zeros((n, 6)), np.zeros((n, 6))
    # Reverse the force accumulation: parent cotangents arrive before children.
    for i, parent in enumerate(model.parent):
        if parent != -1:
            q_bar[i] += f_bar[parent] @ (dAd[i].T @ f[i])
            f_bar[i] += Ad[i] @ f_bar[parent]
        I = model.inertia[i]
        a_bar[i] += I.T @ f_bar[i]
        v_bar[i] += local_bias_jacobian(v[i], I).T @ f_bar[i]
    # --8<-- [end:vjp_force]

    # --8<-- [start:vjp_acceleration]
    # Reverse the acceleration pass, including its velocity-dependent bias.
    for i in reversed(range(n)):
        parent = model.parent[i]
        ap = root if parent == -1 else a[parent]
        acceleration_bar[i] += S @ a_bar[i]
        q_bar[i] += a_bar[i] @ (dAd[i] @ ap)
        if parent != -1:
            a_bar[parent] += Ad[i].T @ a_bar[i]
        v_bar[i] += -motion_cross(S * speed[i]).T @ a_bar[i]
        speed_bar[i] += S @ (motion_cross(v[i]).T @ a_bar[i])
    # --8<-- [end:vjp_acceleration]

    # --8<-- [start:vjp_velocity]
    # Reverse velocity only after every acceleration contribution has arrived.
    for i in reversed(range(n)):
        parent = model.parent[i]
        vp = np.zeros(6) if parent == -1 else v[parent]
        q_bar[i] += v_bar[i] @ (dAd[i] @ vp)
        speed_bar[i] += S @ v_bar[i]
        if parent != -1:
            v_bar[parent] += Ad[i].T @ v_bar[i]
    return q_bar, speed_bar, acceleration_bar
    # --8<-- [end:vjp_velocity]
# --8<-- [end:rnea_vjp]


# --8<-- [start:aba_products]
# --8<-- [start:mass_solve]
def mass_solve(model, q, rhs):
    # Zero speed and zero gravity remove the bias: ABA now solves M(q) x = rhs.
    return aba(model, q, np.zeros(len(q)), rhs, gravity=np.zeros(3))
# --8<-- [end:mass_solve]


# --8<-- [start:aba_jvp]
def aba_jvp(model, q, speed, torque, dq, dv, dtau):
    acceleration = aba(model, q, speed, torque)
    residual_direction = rnea_jvp(model, q, speed, acceleration, dq, dv, np.zeros(len(q)))
    return mass_solve(model, q, dtau - residual_direction)
# --8<-- [end:aba_jvp]


# --8<-- [start:aba_vjp]
def aba_vjp(model, q, speed, torque, acceleration_bar):
    acceleration = aba(model, q, speed, torque)
    z = mass_solve(model, q, acceleration_bar)
    q_bar, speed_bar, _ = rnea_vjp(model, q, speed, acceleration, z)
    return -q_bar, -speed_bar, z
# --8<-- [end:aba_vjp]
# --8<-- [end:aba_products]


# --8<-- [start:step]
# --8<-- [start:step_forward]
def step(model, q, speed, torque, dt):
    acceleration = aba(model, q, speed, torque)
    next_speed = speed + dt * acceleration
    next_q = q + dt * next_speed
    return next_q, next_speed
# --8<-- [end:step_forward]


# --8<-- [start:step_reverse]
def step_vjp(model, q, speed, torque, dt, next_q_bar, next_speed_bar):
    b = next_speed_bar + dt * next_q_bar
    q_bar, speed_bar, torque_bar = aba_vjp(model, q, speed, torque, dt * b)
    return next_q_bar + q_bar, b + speed_bar, torque_bar
# --8<-- [end:step_reverse]
# --8<-- [end:step]


# --8<-- [start:step_direction]
def step_jvp(model, q, speed, torque, dt, dq, dv, dtau):
    da = aba_jvp(model, q, speed, torque, dq, dv, dtau)
    next_dv = dv + dt * da
    next_dq = dq + dt * next_dv
    return next_dq, next_dv
# --8<-- [end:step_direction]


# --8<-- [start:rollout]
def rollout_loss(model, q0, speed0, torques, dt=0.01):
    q, speed = q0.copy(), speed0.copy()
    history = []
    for torque in torques:
        history.append((q.copy(), speed.copy(), torque.copy()))
        q, speed = step(model, q, speed, torque, dt)
    # Goal: finish near the initial pose and at rest; lightly penalize controls.
    loss = 0.5 * np.sum((q - q0)**2) + 0.05 * np.sum(speed**2) + 0.0005 * np.sum(torques**2)
    q_bar, speed_bar = q - q0, 0.1 * speed
    gradient = np.zeros_like(torques)
    for t in reversed(range(len(history))):
        qt, vt, torque = history[t]
        q_bar, speed_bar, torque_bar = step_vjp(model, qt, vt, torque, dt, q_bar, speed_bar)
        gradient[t] = torque_bar + 0.001 * torque
    return loss, gradient
# --8<-- [end:rollout]


# --8<-- [start:policy]
def policy_loss(model, q0, speed0, target, gains, steps=20, dt=0.01):
    stiffness, damping = gains
    q, speed = q0.copy(), speed0.copy()
    history = []
    for _ in range(steps):
        torque = stiffness * (target - q) - damping * speed
        history.append((q.copy(), speed.copy(), torque.copy()))
        q, speed = step(model, q, speed, torque, dt)
    loss = 0.5 * np.sum((q - target)**2) + 0.05 * np.sum(speed**2)
    q_bar, speed_bar = q - target, 0.1 * speed
    gains_bar = np.zeros(2)
    for qt, vt, torque in reversed(history):
        q_bar, speed_bar, torque_bar = step_vjp(model, qt, vt, torque, dt, q_bar, speed_bar)
        gains_bar[0] += torque_bar @ (target - qt)
        gains_bar[1] += torque_bar @ (-vt)
        q_bar += -stiffness * torque_bar
        speed_bar += -damping * torque_bar
    return loss, gains_bar
# --8<-- [end:policy]


# --8<-- [start:com_energy]
def world_poses(model, q):
    rotations, positions = [], []
    for i, parent in enumerate(model.parent):
        Rp = np.eye(3) if parent == -1 else rotations[parent]
        pp = np.zeros(3) if parent == -1 else positions[parent]
        positions.append(pp + Rp @ model.placement_translation[i])
        rotations.append(Rp @ model.placement_rotation[i] @ rotation_z(q[i]))
    return rotations, positions


def center_of_mass(model, q, masses, local_centers):
    rotations, positions = world_poses(model, q)
    centers = np.array([p + R @ c for p, R, c in zip(positions, rotations, local_centers)])
    return np.sum(np.asarray(masses)[:, None] * centers, axis=0) / np.sum(masses)


def kinetic_energy(model, q, speed):
    speed = np.asarray(speed)
    return 0.5 * speed @ crba(model, q) @ speed
# --8<-- [end:com_energy]


# --8<-- [start:constraint]
def planar_jacobian_rate(q, speed):
    # Unit link lengths, as in two_link_arm(). Differentiate each entry of J.
    q1, q2 = q
    v1, v2 = speed
    c, s = np.cos(q1 + q2), np.sin(q1 + q2)
    return np.array([
        [-np.cos(q1)*v1 - c*(v1+v2), -c*(v1+v2)],
        [-np.sin(q1)*v1 - s*(v1+v2), -s*(v1+v2)],
    ])


def constrained_height_acceleration(model, q, speed, torque):
    # A bilateral constraint: the planar arm's hand keeps its current height.
    J = planar_jacobian(q)[1:2, :]
    Jdot = planar_jacobian_rate(q, speed)[1:2, :]
    M = crba(model, q)
    h = rnea(model, q, speed, np.zeros(2))
    K = np.block([[M, -J.T], [J, np.zeros((1, 1))]])
    rhs = np.r_[torque - h, -(Jdot @ speed)]
    solution = np.linalg.solve(K, rhs)
    return solution[:2], solution[2]
# --8<-- [end:constraint]
