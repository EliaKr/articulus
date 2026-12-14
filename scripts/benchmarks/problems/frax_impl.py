"""The problems in JAX, for frax.

The same math as torch_impl, written once per robot and compiled with jax.jit(jax.vmap(...)):
rollouts are lax.scan loops, BPTT runs its gradient steps inside the program, and Jacobians
come from jax.jacrev (faster than jacfwd for these sizes, cross_library.py's adapter). A
floating base's state is kept in body variables, q = [p, qw qx qy qz, joints] and v = [v,
omega, joints] (the layout of Bard and GRiD), and converted to frax's own (world linear
velocity, classical base acceleration) at every dynamics call, inside the compiled program; a
fixed base's q and v are the joints, in Articulus's order (frax is given it).

With several CPU threads the batch is split over that many JAX host devices (padded to a
multiple of them; XLA_FLAGS set by the driver), as cross_library.py's shard mode. On the GPU a
cell is timed in two modes: compute (arguments resident) and end-to-end (host arrays in, host
arrays out).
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


def integrate(q, v, dt, floating=True):
    if not floating:
        return q + dt * v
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

    def __init__(self, articulus, problem, model_name, robots, precision, device, shards=1):
        import frax
        jax.config.update("jax_enable_x64", precision == "double")
        self.dtype = np.float32 if precision == "float" else np.float64
        self.robots, self.shards = robots, shards
        try:
            self.devices = jax.devices("gpu" if device == "cuda" else "cpu")
        except RuntimeError as error:
            raise RuntimeError(f"JAX has no {device} device") from error
        if len(self.devices) < shards:
            raise RuntimeError(f"JAX has {len(self.devices)} {device} devices, expected {shards}")
        self.floating = spec.floating_base(problem, model_name)
        info = spec.model_info(articulus, model_name, self.floating)
        self.info = info
        self.robot = frax.Robot(str(spec.URDFS[model_name]), joint_ordering=list(info.joint_names),
                                floating_base="quaternion" if self.floating else None)
        self.nv = self.robot.nv
        if problem == "ik":
            # frax's joint frames are the frames of the bodies they carry: a site is its body's
            # joint transform times the site's placement.
            model = spec.load_articulus(articulus, model_name, self.floating)
            joints, placements = [], []
            for site in spec.IK_SITES[model_name]:
                body, placement = spec.site_placement(model_name, site)
                joints.append(self.robot.joint_name_to_index[
                    model.joint_name(model.body_names.index(body))])
                placements.append(placement)
            self.frame_joints = jnp.array(joints)
            self.frame_placements = np.stack(placements)
            base_cols = 6 if self.floating else 0
            self.frame_chains = tuple(
                jnp.asarray([c for c in np.where(np.asarray(self.robot.velocity_mask[j]))[0]
                             if c >= base_cols])
                for j in joints
            )

    def integrate(self, q, v, dt):
        return integrate(q, v, dt, self.floating)

    def joints(self, x, tangent=False):
        offset = (6 if tangent else 7) if self.floating else 0
        return x[offset:]

    def with_joints(self, joints):
        """A tangent vector (torques) zero on the base."""
        if not self.floating:
            return joints
        return jnp.concatenate([jnp.zeros(6, joints.dtype), joints])

    def put(self, x):
        """A host array (robots first) on the device(s), padded and sharded over the CPU
        devices if any."""
        if not (isinstance(x, np.ndarray) and x.dtype == self.dtype and x.flags.c_contiguous):
            x = np.ascontiguousarray(x, dtype=self.dtype)
        if self.shards == 1:
            return jax.device_put(x, self.devices[0])
        padded = -(-self.robots // self.shards) * self.shards
        if padded != x.shape[0]:
            x = np.concatenate([x, np.repeat(x[-1:], padded - x.shape[0], axis=0)])
        mesh = jax.sharding.Mesh(np.array(self.devices[:self.shards]), ("batch",))
        partition = jax.sharding.PartitionSpec("batch", *([None] * (x.ndim - 1)))
        return jax.device_put(x, jax.sharding.NamedSharding(mesh, partition))

    def host(self, x):
        return np.asarray(x)[:self.robots]

    # --- dynamics (a floating base in body variables)
    def forward_dynamics(self, q, v, tau, robot=None):
        robot = robot or self.robot
        if not self.floating:
            return robot.forward_dynamics(q, v, tau, None)
        rot = _rotation(q[3:7])
        vf = jnp.concatenate([rot @ v[0:3], v[3:6], v[6:]])
        tf = jnp.concatenate([rot @ tau[0:3], tau[3:6], tau[6:]])
        af = robot.forward_dynamics(q, vf, tf, None)
        linear = rot.T @ af[0:3] - jnp.cross(v[3:6], v[0:3])
        return jnp.concatenate([linear, af[3:6], af[6:]])

    def inverse_dynamics(self, q, v, a):
        gravity = jnp.array(GRAVITY, dtype=q.dtype)
        if not self.floating:
            return self.robot.rnea(q, v, a, gravity, None)
        rot = _rotation(q[3:7])
        vf = jnp.concatenate([rot @ v[0:3], v[3:6], v[6:]])
        af = jnp.concatenate([rot @ (a[0:3] + jnp.cross(v[3:6], v[0:3])), a[3:6], a[6:]])
        tf = self.robot.rnea(q, vf, af, gravity, None)
        return jnp.concatenate([rot.T @ tf[0:3], tf[3:6], tf[6:]])

    def mass_matrix(self, q):
        m = self.robot.crba(q)
        if not self.floating:
            return m
        rot = _rotation(q[3:7])
        m = m.at[0:3, :].set(rot.T @ m[0:3, :])
        return m.at[:, 0:3].set(m[:, 0:3] @ rot)

    def with_scale(self, scale):
        """A frax Robot whose links carry this robot's inertia scale (traced). frax has no
        per-robot parameters; this swaps traced arrays into a shallow copy of its model."""
        robot = copy.copy(self.robot)
        robot.link_masses = scale * self.robot.link_masses
        robot.link_local_inertias = scale[:, None, None] * self.robot.link_local_inertias
        return robot

    def frames(self, q):
        """Rotations (F, 3, 3), positions (F, 3) and world-aligned analytical Jacobians
        (F, 6, nv), rows [linear; angular], columns in the body-variable tangent."""
        tfs = self.robot.joint_to_world_transforms(q)
        placements = jnp.asarray(self.frame_placements, dtype=q.dtype)
        site_tfs = tfs[self.frame_joints] @ placements
        rot, pos = site_tfs[:, :3, :3], site_tfs[:, :3, 3]
        if self.floating:
            r_base = _rotation(q[3:7])
            p_base = q[0:3]
            zero3 = jnp.zeros((3, 3), dtype=q.dtype)
        jacs = []
        for idx, chain in enumerate(self.frame_chains):
            j_mat = self.robot._frame_jacobian(tfs, placements[idx], chain)
            if self.floating:
                d = pos[idx] - p_base
                d_skew = jnp.array([[0.0, -d[2], d[1]], [d[2], 0.0, -d[0]],
                                    [-d[1], d[0], 0.0]], dtype=q.dtype)
                j_mat = j_mat.at[:3, 0:3].set(r_base)
                j_mat = j_mat.at[3:, 0:3].set(zero3)
                j_mat = j_mat.at[:3, 3:6].set(-d_skew @ r_base)
                j_mat = j_mat.at[3:, 3:6].set(r_base)
            jacs.append(j_mat)
        return rot, pos, jnp.stack(jacs, axis=0)

    # canonical <-> frax body variables (untimed)
    def q_in(self, q):
        return spec.q_to_pwxyz(q, self.floating)

    def q_out(self, q):
        return spec.q_from_pwxyz(np.asarray(q, dtype=np.float64), self.floating)

    def v_in(self, v):
        return spec.swap_base(v, self.floating)

    def v_out(self, v):
        return spec.swap_base(np.asarray(v, dtype=np.float64), self.floating)


class _Cell:
    """`fn` (jit(vmap)) of the host arguments `host`; run(mode) times it on resident arguments
    (compute) or from the host arrays to host outputs (end-to-end)."""

    mode = "compute"

    def __init__(self, lib, fn, host):
        self.lib, self.fn = lib, jax.jit(jax.vmap(fn))
        self.host_args = [np.ascontiguousarray(x, dtype=lib.dtype) for x in host]
        self.args = [lib.put(x) for x in self.host_args]

    def run(self, mode="compute"):
        if mode == "end-to-end":
            result = self.fn(*[self.lib.put(x) for x in self.host_args])
            return jax.tree_util.tree_map(self.lib.host, result)
        result = self.fn(*self.args)
        jax.block_until_ready(result)
        return result

    def numpy(self, result):
        return [np.asarray(self.lib.host(x), dtype=np.float64)
                for x in jax.tree_util.tree_leaves(result)]


class Simulation(_Cell):
    def __init__(self, lib, inputs, info):
        kp, kd = jnp.asarray(info.kp, lib.dtype), jnp.asarray(info.kd, lib.dtype)
        scaled = inputs.scale is not None

        def _step_rollout(q, v, target, robot):
            def step(carry, _):
                q, v = carry
                tau = lib.with_joints(kp * (target - lib.joints(q)) - kd * lib.joints(v, True))
                v = v + spec.DT * lib.forward_dynamics(q, v, tau, robot)
                return (lib.integrate(q, v, spec.DT), v), None
            (q, v), _ = jax.lax.scan(step, (q, v), None, length=spec.SIM_STEPS)
            return q, v

        if scaled:
            def rollout(q, v, target, scale):
                return _step_rollout(q, v, target, lib.with_scale(scale))
            scale = np.ones((lib.robots, lib.nv))
            # frax's links: (with a floating base, five massless virtual base links, then) the
            # moving bodies in Articulus's order.
            scale[:, lib.nv - inputs.scale.shape[1]:] = inputs.scale
            host_args = (lib.q_in(inputs.q), lib.v_in(inputs.v), inputs.q_target, scale)
        else:
            def rollout(q, v, target):
                return _step_rollout(q, v, target, None)
            host_args = (lib.q_in(inputs.q), lib.v_in(inputs.v), inputs.q_target)
        super().__init__(lib, rollout, host_args)

    def outputs(self, result):
        q, v = self.numpy(result)
        return {"q": self.lib.q_out(q), "v": self.lib.v_out(v)}


class Bptt(_Cell):
    def __init__(self, lib, inputs, info):
        control_scale = jnp.asarray(spec.BPTT_CONTROL_SCALE * info.inertia, lib.dtype)

        def loss(u, q, v, target):
            def step(carry, u_k):
                q, v, total = carry
                tau = lib.with_joints(control_scale * u_k)
                v = v + spec.DT * lib.forward_dynamics(q, v, tau)
                q = lib.integrate(q, v, spec.DT)
                return (q, v, total + jnp.sum((lib.joints(q) - target) ** 2)), None
            (_, _, total), _ = jax.lax.scan(step, (q, v, jnp.zeros((), q.dtype)), u)
            return total / spec.BPTT_STEPS + spec.BPTT_EFFORT_WEIGHT * jnp.sum(u * u)

        def solve(q, v, target):
            def iteration(u, _):
                value, grad = jax.value_and_grad(loss)(u, q, v, target)
                return u - spec.BPTT_LEARNING_RATE * grad, value
            u0 = jnp.zeros((spec.BPTT_STEPS, target.shape[0]), q.dtype)
            u, losses = jax.lax.scan(iteration, u0, None, length=spec.BPTT_ITERATIONS)
            return losses, u

        super().__init__(lib, solve, (lib.q_in(inputs.q), lib.v_in(inputs.v), inputs.q_target))

    def outputs(self, result):
        losses, u = self.numpy(result)
        # Per robot losses here; the other implementations report the sum over robots.
        return {"loss": losses.sum(axis=0), "u": u}


@jax.custom_vjp
def _dls_step(jac, error, damping):
    """Damped least-squares step ``dq = J^T (J J^T + lambda I)^(-1) e``.

    Uses Cholesky on the SPD Gram matrix ``A = J J^T + lambda I`` and exploits the
    rank-1 structure of ``dA = -v y^T`` in the backward pass:
        ``dJ = y (dq_bar - J^T v)^T - v dq^T``
    avoiding full ``(M x M) @ (M x nv)`` backward GEMMs and LU pivot sorting.
    """
    gram = jnp.matmul(jac, jnp.swapaxes(jac, -1, -2)) + damping
    c, lower = jax.scipy.linalg.cho_factor(gram, lower=True)
    y = jax.scipy.linalg.cho_solve((c, lower), error[..., None])[..., 0]
    return jnp.einsum("...ji,...j->...i", jac, y)


def _dls_step_fwd(jac, error, damping):
    gram = jnp.matmul(jac, jnp.swapaxes(jac, -1, -2)) + damping
    c, lower = jax.scipy.linalg.cho_factor(gram, lower=True)
    y = jax.scipy.linalg.cho_solve((c, lower), error[..., None])[..., 0]
    dq = jnp.einsum("...ji,...j->...i", jac, y)
    return dq, (jac, c, y, dq)


def _dls_step_bwd(res, dq_bar):
    jac, c, y, dq = res
    y_bar = jnp.einsum("...ij,...j->...i", jac, dq_bar)
    v = jax.scipy.linalg.cho_solve((c, True), y_bar[..., None])[..., 0]
    w = jnp.einsum("...ji,...j->...i", jac, v)
    jac_bar = y[..., :, None] * (dq_bar - w)[..., None, :] - v[..., :, None] * dq[..., None, :]
    return jac_bar, v, None


_dls_step.defvjp(_dls_step_fwd, _dls_step_bwd)


class InverseKinematics(_Cell):
    def __init__(self, lib, inputs, info):
        rows = 6 * len(lib.frame_joints)
        damping = spec.IK_DAMPING * jnp.eye(rows, dtype=lib.dtype)

        def solve(q, target_p, target_r):
            def iteration(q, _):
                rot, pos, jac = lib.frames(q)
                e_lin = target_p - pos
                e_ang = jax.vmap(_skew_vee)(target_r @ jnp.swapaxes(rot, -1, -2))
                error = jnp.concatenate([e_lin, e_ang], axis=-1).reshape(-1)
                jac = jac.reshape(rows, -1)
                dq = _dls_step(jac, error, damping)
                return lib.integrate(q, dq, 1.0), None
            q, _ = jax.lax.scan(iteration, q, None, length=spec.IK_ITERATIONS)
            return q

        def solve_and_grad(q, target_p, target_r, goal):
            def loss(target_p, theta):
                rotations = jax.vmap(_rotation_exp)(theta) @ target_r
                q_k = solve(q, target_p, rotations)
                return jnp.sum((lib.joints(q_k) - goal) ** 2), q_k
            (_, q_k), grads = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(
                target_p, jnp.zeros_like(target_p))
            return q_k, grads[0], grads[1]

        super().__init__(lib, solve_and_grad, (lib.q_in(inputs.q), inputs.target_p,
                                               inputs.target_r, inputs.q_goal[:, info.jq:]))

    def outputs(self, result):
        q, grad_p, grad_theta = self.numpy(result)
        return {"q": self.lib.q_out(q), "grad_p": grad_p, "grad_theta": grad_theta}


class Trajopt(_Cell):
    """Dynamics and dense derivatives at every knot, by jax.jacrev, with the configuration
    perturbed in the tangent space."""

    def __init__(self, lib, problem, inputs):
        if problem == "trajopt_fd":
            def evaluate(q, v, x):
                f = lambda d, v, x: lib.forward_dynamics(lib.integrate(q, d, 1.0), v, x)
                zero = jnp.zeros_like(v)
                y, pullback = jax.vjp(f, zero, v, x)
                dq, dv, dx = jax.vmap(pullback)(jnp.eye(lib.nv, dtype=v.dtype))
                return y, dq, dv, dx
        else:
            def evaluate(q, v, x):
                f = lambda d, v: lib.inverse_dynamics(lib.integrate(q, d, 1.0), v, x)
                zero = jnp.zeros_like(v)
                y, pullback = jax.vjp(f, zero, v)
                dq, dv = jax.vmap(pullback)(jnp.eye(lib.nv, dtype=v.dtype))
                return y, dq, dv, lib.mass_matrix(q)
        other = inputs.tau if problem == "trajopt_fd" else inputs.a
        super().__init__(lib, evaluate, (lib.q_in(inputs.q), lib.v_in(inputs.v),
                                         lib.v_in(other)))

    def outputs(self, result):
        x, dq, dv, dx = self.numpy(result)
        swap = lambda m: spec.swap_tangent_matrix(m, floating=self.lib.floating)
        return {"x": self.lib.v_out(x), "dq": swap(dq), "dv": swap(dv), "dx": swap(dx)}


PROBLEMS = {"sim": Simulation, "sim_dr": Simulation, "bptt": Bptt, "ik": InverseKinematics}


def make(problem, model_name, robots, precision, device, threads, inputs, info):
    import articulus
    lib = Frax(articulus, problem, model_name, robots, precision, device,
               shards=threads if device == "cpu" else 1)
    if problem in ("trajopt_fd", "trajopt_id"):
        return Trajopt(lib, problem, inputs)
    if problem == "sim_contacts":
        raise NotImplementedError("frax has no contact dynamics")
    return PROBLEMS[problem](lib, inputs, info)
