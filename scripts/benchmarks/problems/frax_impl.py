"""The problems in JAX, for frax.

The same math as torch_impl, written once per robot and compiled with jax.jit(jax.vmap(...)):
rollouts are lax.scan loops, BPTT runs its gradient steps inside the program, and Jacobians
come from jax.jacfwd, frax's own route to derivatives. frax's state is kept in body variables,
q = [p, qw qx qy qz, joints] and v = [v, omega, joints] (the layout of Bard and GRiD), and
converted to frax's own (world linear velocity, classical base acceleration) at every dynamics
call, inside the compiled program.
"""

from __future__ import annotations

import copy

import jax
import jax.numpy as jnp
import numpy as np

from . import spec

GRAVITY = (0.0, 0.0, 9.81, 0.0, 0.0, 0.0)   # frax's spatial base acceleration for gravity


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return jnp.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def _rotation(quat):
    w, x, y, z = quat
    return jnp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _se3_exp_increment(omega, v):
    theta2 = omega @ omega
    small = theta2 < 1e-8
    # Safe argument where the series is used, so the discarded branch has a finite gradient.
    safe2 = jnp.where(small, 1.0, theta2)
    theta = jnp.sqrt(safe2)
    half = 0.5 * theta
    sinc_half = jnp.where(small, 0.5 - theta2 / 48.0, jnp.sin(half) / theta)
    cos_half = jnp.where(small, 1.0 - theta2 / 8.0, jnp.cos(half))
    quat = jnp.concatenate([cos_half[None], sinc_half * omega])
    c1 = jnp.where(small, 0.5 - theta2 / 24.0, (1.0 - jnp.cos(theta)) / safe2)
    c2 = jnp.where(small, 1.0 / 6.0 - theta2 / 120.0, (theta - jnp.sin(theta)) / (safe2 * theta))
    w_x_v = jnp.cross(omega, v)
    return quat, v + c1 * w_x_v + c2 * jnp.cross(omega, w_x_v)


def integrate(q, v, dt):
    quat = q[3:7]
    dquat, dp = _se3_exp_increment(dt * v[3:6], dt * v[0:3])
    new_quat = _quat_mul(quat, dquat)
    new_quat = new_quat / jnp.linalg.norm(new_quat)
    return jnp.concatenate([q[0:3] + _rotation(quat) @ dp, new_quat, q[7:] + dt * v[6:]])


def _skew_vee(m):
    return 0.5 * jnp.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])


def _rotation_exp(theta):
    angle2 = theta @ theta
    small = angle2 < 1e-8
    safe2 = jnp.where(small, 1.0, angle2)
    angle = jnp.sqrt(safe2)
    k = jnp.array([[0.0, -theta[2], theta[1]], [theta[2], 0.0, -theta[0]],
                   [-theta[1], theta[0], 0.0]], dtype=theta.dtype)
    a = jnp.where(small, 1.0 - angle2 / 6.0, jnp.sin(angle) / angle)
    b = jnp.where(small, 0.5 - angle2 / 24.0, (1.0 - jnp.cos(angle)) / safe2)
    return jnp.eye(3, dtype=theta.dtype) + a * k + b * (k @ k)


class Frax:
    name = "frax"

    def __init__(self, articulus, model_name, robots, precision, device, ik=False):
        import frax
        jax.config.update("jax_enable_x64", precision == "double")
        self.dtype = np.float32 if precision == "float" else np.float64
        self.robots = robots
        try:
            self.device = jax.devices("gpu" if device == "cuda" else "cpu")[0]
        except RuntimeError as error:
            raise RuntimeError(f"JAX has no {device} device") from error
        info = spec.model_info(articulus, model_name)
        self.robot = frax.Robot(str(spec.URDFS[model_name]), joint_ordering=list(info.joint_names),
                                floating_base="quaternion")
        self.nv = self.robot.nv
        if ik:
            # The IK bodies are the children of these joints, at the joints' origins.
            model = spec.load_articulus(articulus, model_name)
            self.frame_joints = jnp.array([
                self.robot.joint_name_to_index[model.joint_name(model.body_names.index(body))]
                for body in spec.IK_BODIES])

    def put(self, x):
        return jax.device_put(np.ascontiguousarray(x, dtype=self.dtype), self.device)

    # --- dynamics in body variables
    def forward_dynamics(self, q, v, tau, robot=None):
        robot = robot or self.robot
        rot = _rotation(q[3:7])
        vf = jnp.concatenate([rot @ v[0:3], v[3:6], v[6:]])
        tf = jnp.concatenate([rot @ tau[0:3], tau[3:6], tau[6:]])
        af = robot.forward_dynamics(q, vf, tf, None)
        linear = rot.T @ af[0:3] - jnp.cross(v[3:6], v[0:3])
        return jnp.concatenate([linear, af[3:6], af[6:]])

    def inverse_dynamics(self, q, v, a):
        rot = _rotation(q[3:7])
        vf = jnp.concatenate([rot @ v[0:3], v[3:6], v[6:]])
        af = jnp.concatenate([rot @ (a[0:3] + jnp.cross(v[3:6], v[0:3])), a[3:6], a[6:]])
        tf = self.robot.rnea(q, vf, af, jnp.array(GRAVITY), None)
        return jnp.concatenate([rot.T @ tf[0:3], tf[3:6], tf[6:]])

    def mass_matrix(self, q):
        rot = _rotation(q[3:7])
        t = jnp.eye(self.nv).at[0:3, 0:3].set(rot)
        return t.T @ self.robot.crba(q) @ t

    def with_scale(self, scale):
        """A frax Robot whose links carry this robot's inertia scale (traced). frax has no
        per-robot parameters; this swaps traced arrays into a shallow copy of its model."""
        robot = copy.copy(self.robot)
        robot.link_masses = scale * self.robot.link_masses
        robot.link_local_inertias = scale[:, None, None] * self.robot.link_local_inertias
        return robot

    def frames(self, q):
        """Rotations (F, 3, 3), positions (F, 3) and world-aligned Jacobians (F, 6, nv), rows
        [linear; angular], columns the body-variable tangent."""
        def pose(delta):
            transforms = self.robot.joint_to_world_transforms(integrate(q, delta, 1.0))
            return transforms[self.frame_joints]
        zero = jnp.zeros(self.nv, dtype=q.dtype)
        transforms, tangent = jax.linearize(pose, zero)
        derivative = jax.vmap(tangent, out_axes=-1)(jnp.eye(self.nv, dtype=q.dtype))
        rot, pos = transforms[:, :3, :3], transforms[:, :3, 3]
        linear = derivative[:, :3, 3, :]
        dr = derivative[:, :3, :3, :]
        # omega^ = dR R^T, column by column
        omega = jnp.einsum("fijn,fkj->fikn", dr, rot)
        angular = 0.5 * jnp.stack([omega[:, 2, 1] - omega[:, 1, 2], omega[:, 0, 2] - omega[:, 2, 0],
                                   omega[:, 1, 0] - omega[:, 0, 1]], axis=1)
        return rot, pos, jnp.concatenate([linear, angular], axis=1)


def _block(x):
    jax.block_until_ready(x)
    return x


class _Cell:
    mode = "end-to-end"

    def __init__(self, lib):
        self.lib = lib


class Simulation(_Cell):
    def __init__(self, lib, inputs, info):
        super().__init__(lib)
        kp, kd = jnp.asarray(info.kp, lib.dtype), jnp.asarray(info.kd, lib.dtype)
        scaled = inputs.scale is not None

        def rollout(q, v, target, scale):
            robot = lib.with_scale(scale) if scaled else None

            def step(carry, _):
                q, v = carry
                joints = kp * (target - q[7:]) - kd * v[6:]
                tau = jnp.concatenate([jnp.zeros(6, q.dtype), joints])
                v = v + spec.DT * lib.forward_dynamics(q, v, tau, robot)
                return (integrate(q, v, spec.DT), v), None
            (q, v), _ = jax.lax.scan(step, (q, v), None, length=spec.SIM_STEPS)
            return q, v

        self.fn = jax.jit(jax.vmap(rollout))
        self.args = (lib.put(spec.q_to_pwxyz(inputs.q)), lib.put(spec.swap_base(inputs.v)),
                     lib.put(inputs.q_target), lib.put(self._frax_scale(inputs)))

    def _frax_scale(self, inputs):
        scale = np.ones((self.lib.robots, self.lib.nv))
        if inputs.scale is not None:
            # frax's links: five massless virtual base links, the base, then the joints' links
            # in Articulus's order; Articulus's bodies: the base, then the joints' bodies.
            scale[:, 5:] = inputs.scale
        return scale

    def run(self):
        return _block(self.fn(*self.args))

    def outputs(self, result):
        q, v = (np.asarray(x, dtype=np.float64) for x in result)
        return {"q": spec.q_from_pwxyz(q), "v": spec.swap_base(v)}


class Bptt(_Cell):
    def __init__(self, lib, inputs, info):
        super().__init__(lib)

        def loss(u, q, v, target):
            def step(carry, u_k):
                q, v, total = carry
                tau = jnp.concatenate([jnp.zeros(6, q.dtype), u_k])
                v = v + spec.DT * lib.forward_dynamics(q, v, tau)
                q = integrate(q, v, spec.DT)
                return (q, v, total + jnp.sum((q[7:] - target) ** 2)), None
            (_, _, total), _ = jax.lax.scan(step, (q, v, jnp.zeros((), q.dtype)), u)
            return total / spec.BPTT_STEPS + spec.BPTT_EFFORT_WEIGHT * jnp.sum(u * u)

        def solve(q, v, target):
            def iteration(u, _):
                value, grad = jax.value_and_grad(loss)(u, q, v, target)
                return u - spec.BPTT_LEARNING_RATE * grad, value
            u0 = jnp.zeros((spec.BPTT_STEPS, target.shape[0]), q.dtype)
            u, losses = jax.lax.scan(iteration, u0, None, length=spec.BPTT_ITERATIONS)
            return losses, u

        self.fn = jax.jit(jax.vmap(solve))
        self.args = (lib.put(spec.q_to_pwxyz(inputs.q)), lib.put(spec.swap_base(inputs.v)),
                     lib.put(inputs.q_target))

    def run(self):
        return _block(self.fn(*self.args))

    def outputs(self, result):
        losses, u = (np.asarray(x, dtype=np.float64) for x in result)
        # Per robot losses here; the torch implementations report the sum over robots.
        return {"loss": losses.sum(axis=0), "u": u}


class InverseKinematics(_Cell):
    backward = True

    def __init__(self, lib, inputs, info):
        super().__init__(lib)
        rows = 6 * len(spec.IK_BODIES)
        damping = spec.IK_DAMPING * jnp.eye(rows, dtype=lib.dtype)

        def solve(q, target_p, target_r):
            def iteration(q, _):
                rot, pos, jac = lib.frames(q)
                e_lin = target_p - pos
                e_ang = jax.vmap(_skew_vee)(target_r @ jnp.swapaxes(rot, -1, -2))
                error = jnp.concatenate([e_lin, e_ang], axis=-1).reshape(-1)
                jac = jac.reshape(rows, -1)
                step = jnp.linalg.solve(jac @ jac.T + damping, error)
                return integrate(q, jac.T @ step, 1.0), None
            q, _ = jax.lax.scan(iteration, q, None, length=spec.IK_ITERATIONS)
            return q

        def solve_and_grad(q, target_p, target_r, goal):
            def loss(target_p, theta):
                rotations = jax.vmap(_rotation_exp)(theta) @ target_r
                q_k = solve(q, target_p, rotations)
                return jnp.sum((q_k[7:] - goal) ** 2), q_k
            (_, q_k), grads = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(
                target_p, jnp.zeros_like(target_p))
            return q_k, grads[0], grads[1]

        self.fn = jax.jit(jax.vmap(solve_and_grad if self.backward else solve))
        self.args = (lib.put(spec.q_to_pwxyz(inputs.q)), lib.put(inputs.target_p),
                     lib.put(inputs.target_r))
        if self.backward:
            self.args += (lib.put(inputs.q_goal[:, 7:]),)

    def run(self):
        return _block(self.fn(*self.args))

    def outputs(self, result):
        if not self.backward:
            return {"q": spec.q_from_pwxyz(np.asarray(result, dtype=np.float64))}
        q, grad_p, grad_theta = (np.asarray(x, dtype=np.float64) for x in result)
        return {"q": spec.q_from_pwxyz(q), "grad_p": grad_p, "grad_theta": grad_theta}


class Trajopt(_Cell):
    """Dynamics and dense derivatives at every knot, by jax.jacfwd, with the configuration
    perturbed in the tangent space; from host inputs to host outputs, or with `resident` from
    device arrays to device arrays."""

    def __init__(self, problem, model_name, robots, precision, device, inputs, resident=False):
        import articulus
        super().__init__(Frax(articulus, model_name, robots, precision, device))
        lib = self.lib
        if problem == "trajopt_fd":
            def evaluate(q, v, x):
                f = lambda d, v, x: lib.forward_dynamics(integrate(q, d, 1.0), v, x)
                value = f(jnp.zeros_like(v), v, x)
                dq, dv, dx = jax.jacfwd(f, argnums=(0, 1, 2))(jnp.zeros_like(v), v, x)
                return value, dq, dv, dx
        else:
            def evaluate(q, v, x):
                f = lambda d, v: lib.inverse_dynamics(integrate(q, d, 1.0), v, x)
                value = f(jnp.zeros_like(v), v)
                dq, dv = jax.jacfwd(f, argnums=(0, 1))(jnp.zeros_like(v), v)
                return value, dq, dv, lib.mass_matrix(q)
        self.fn = jax.jit(jax.vmap(evaluate))
        self.host = (np.ascontiguousarray(spec.q_to_pwxyz(inputs.q), dtype=lib.dtype),
                     np.ascontiguousarray(spec.swap_base(inputs.v), dtype=lib.dtype),
                     np.ascontiguousarray(spec.swap_base(
                         inputs.tau if problem == "trajopt_fd" else inputs.a), dtype=lib.dtype))
        self.resident = resident
        if resident:
            self.mode = "device-resident"
            self.device_args = [jax.device_put(x, lib.device) for x in self.host]

    def run(self):
        if self.resident:
            return jax.block_until_ready(self.fn(*self.device_args))
        args = [jax.device_put(x, self.lib.device) for x in self.host]
        return tuple(np.asarray(x) for x in self.fn(*args))

    def outputs(self, result):
        x, dq, dv, dx = (np.asarray(t, dtype=np.float64) for t in result)
        swap = spec.swap_tangent_matrix
        return {"x": spec.swap_base(x), "dq": swap(dq), "dv": swap(dv), "dx": swap(dx)}


class LibraryFactory:
    """torch_impl.LIBRARIES-compatible entry point: LIBRARIES["frax"](model, robots, ...)."""

    def __call__(self, model_name, robots, precision, device, ik=False):
        import articulus
        return Frax(articulus, model_name, robots, precision, device, ik)


LIBRARIES = {"frax": LibraryFactory()}
PROBLEMS = {"sim": Simulation, "sim_dr": Simulation, "bptt": Bptt, "ik": InverseKinematics}
