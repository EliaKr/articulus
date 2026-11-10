"""Articulus's native (NumPy) batch paths, and the trajectory-optimization problems of every
library.

The trajopt problems are timed end to end, from host inputs to host outputs, as a solver that
runs on the host consumes them: the knots' states go in, the dynamics and their dense
derivatives come out, in each library's own layout (converted to the canonical one untimed).
"""

from __future__ import annotations

import numpy as np

from . import spec


class ArticulusSimdSimulation:
    """sim / sim_dr on articulus.batch: SIMD dynamics and integration, NumPy controller."""

    mode = "end-to-end"

    def __init__(self, model_name, robots, precision, inputs, info):
        import articulus
        self.batch = articulus.batch
        self.dtype = np.float32 if precision == "float" else np.float64
        self.model = spec.load_articulus(articulus, model_name, precision)
        workspace_type = (self.batch.BatchWorkspace if precision == "double"
                          else self.batch.BatchWorkspace32)
        self.workspace = workspace_type(self.model, robots, threads=1)
        self.robots = robots
        self.lib = type("Lib", (), {"name": "Articulus"})
        as_batch_last = lambda x: np.ascontiguousarray(x.T.astype(self.dtype))
        self.q0, self.v0 = as_batch_last(inputs.q), as_batch_last(inputs.v)
        self.target = as_batch_last(inputs.q_target)
        self.kp = info.kp.astype(self.dtype)[:, None]
        self.kd = info.kd.astype(self.dtype)[:, None]
        self.tau = np.zeros_like(self.v0)
        if inputs.scale is not None:
            self._upload(inputs.scale)

    def _upload(self, scale):
        bodies = range(self.model.num_bodies)
        mass = np.array([self.model.inertia(b).mass for b in bodies])
        com = np.array([self.model.inertia(b).com for b in bodies])
        rot = np.array([self.model.inertia(b).inertia_com for b in bodies])
        full = np.concatenate([np.ones((1, self.robots)), scale.T], axis=0)  # (bodies, robots)
        cast = lambda x: np.ascontiguousarray(x.astype(self.dtype))
        self.workspace.upload_inertias(
            cast(full * mass[:, None]),
            cast(np.broadcast_to(com[:, :, None], com.shape + (self.robots,))),
            cast(full[:, None, None, :] * rot[:, :, :, None]))

    def run(self):
        q, v, tau = self.q0, self.v0.copy(), self.tau
        for _ in range(spec.SIM_STEPS):
            tau[6:] = self.kp * (self.target - q[7:]) - self.kd * v[6:]
            a = np.asarray(self.batch.aba(self.workspace, q, v, tau))
            v += spec.DT * a
            q = np.asarray(self.batch.integrate(self.workspace, q, v, spec.DT))
        return q, v

    def outputs(self, result):
        q, v = result
        return {"q": q.T.astype(np.float64), "v": v.T.astype(np.float64)}


class _ArticulusSimdProblem:
    """A problem's loop on articulus.batch (SIMD, one thread) and articulus.manifold, with its
    backward pass written out by hand from the library's VJPs: no autograd. Arrays are
    (dim, robots), the batch's layout; the floating base is the SE(3) part of q."""

    mode = "end-to-end"

    def __init__(self, model_name, robots, precision, ik_frames=False):
        import articulus
        self.batch, self.manifold = articulus.batch, articulus.manifold
        self.dtype = np.float32 if precision == "float" else np.float64
        self.model = spec.load_articulus(articulus, model_name, precision, ik_frames=ik_frames)
        if self.model.nq != self.model.nv + 1:
            raise ValueError("the native problems assume a floating base and 1-dof joints")
        workspace_type = (self.batch.BatchWorkspace if precision == "double"
                          else self.batch.BatchWorkspace32)
        self.workspace = workspace_type(self.model, robots, threads=1)
        self.robots = robots
        self.lib = type("Lib", (), {"name": "Articulus"})

    def as_batch_last(self, x):
        return np.ascontiguousarray(np.moveaxis(np.asarray(x), 0, -1).astype(self.dtype))

    def integrate_vjp(self, xi, q_bar):
        """Cotangents of (q, dq) for q' = integrate(q, dq, 1) with dq's base part xi, given the
        cotangent q_bar of q': the base is q (x) exp(xi), the joints q + dq."""
        m = self.manifold
        xi = np.ascontiguousarray(xi.T)
        base_bar, increment_bar = m.se3_compose_vjp(m.se3_exp(xi),
                                                    np.ascontiguousarray(q_bar[:6].T))
        dq_bar = np.empty_like(q_bar)
        dq_bar[:6] = m.se3_exp_vjp(xi, increment_bar).T
        dq_bar[6:] = q_bar[6:]
        previous = np.empty_like(q_bar)
        previous[:6] = base_bar.T
        previous[6:] = q_bar[6:]
        return previous, dq_bar


class ArticulusSimdBptt(_ArticulusSimdProblem):
    """bptt: the rollout forward with aba and integrate, then backward with aba_vjp and the
    SE(3) VJPs, one step at a time."""

    def __init__(self, model_name, robots, precision, inputs, info):
        super().__init__(model_name, robots, precision)
        self.q0, self.v0 = self.as_batch_last(inputs.q), self.as_batch_last(inputs.v)
        self.target = self.as_batch_last(inputs.q_target)

    def loss_and_grad(self, u):
        batch, ws, nv = self.batch, self.workspace, self.model.nv
        steps, dt = spec.BPTT_STEPS, spec.DT
        q, v = self.q0, self.v0
        states, loss = [], 0.0
        for k in range(steps):
            tau = np.zeros((nv, self.robots), self.dtype)
            tau[6:] = u[k]
            v_next = v + dt * np.asarray(batch.aba(ws, q, v, tau))
            q_next = np.asarray(batch.integrate(ws, q, v_next, dt))
            states.append((q, v, tau, v_next, q_next))
            loss += float(((q_next[7:] - self.target) ** 2).sum())
            q, v = q_next, v_next
        loss = loss / steps + spec.BPTT_EFFORT_WEIGHT * float((u * u).sum())
        # Backward, from the last step: q_bar and v_bar are the cotangents of the state after
        # step k, q in the tangent space.
        q_bar = np.zeros((nv, self.robots), self.dtype)
        v_bar = np.zeros_like(q_bar)
        u_bar = 2.0 * spec.BPTT_EFFORT_WEIGHT * u
        for k in reversed(range(steps)):
            q_k, v_k, tau, v_next, q_next = states[k]
            q_bar[6:] += (2.0 / steps) * (q_next[7:] - self.target)
            q_bar, dq_bar = self.integrate_vjp(dt * v_next[:6], q_bar)
            v_bar = v_bar + dt * dq_bar                          # now the cotangent of v_next
            _, tau_bar, aba_q_bar, aba_v_bar = batch.aba_vjp(ws, q_k, v_k, tau, dt * v_bar)
            q_bar += aba_q_bar
            v_bar = v_bar + aba_v_bar
            u_bar[k] += np.asarray(tau_bar)[6:]
        return loss, u_bar

    def run(self):
        u = np.zeros((spec.BPTT_STEPS, self.model.nv - 6, self.robots), self.dtype)
        losses = []
        for _ in range(spec.BPTT_ITERATIONS):
            loss, grad = self.loss_and_grad(u)
            u = u - self.dtype(spec.BPTT_LEARNING_RATE) * grad
            losses.append(loss)
        return np.array(losses), u

    def outputs(self, result):
        losses, u = result
        return {"loss": losses.astype(np.float64), "u": np.moveaxis(u, -1, 0).astype(np.float64)}


def _hat(w):
    """(..., 3) -> (..., 3, 3) skew matrices."""
    zero = np.zeros_like(w[..., 0])
    return np.stack([np.stack([zero, -w[..., 2], w[..., 1]], -1),
                     np.stack([w[..., 2], zero, -w[..., 0]], -1),
                     np.stack([-w[..., 1], w[..., 0], zero], -1)], -2)


def _vee_antisymmetric(m):
    """vee(m - m^T) for (..., 3, 3)."""
    return np.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0],
                     m[..., 1, 0] - m[..., 0, 1]], -1)


class ArticulusSimdInverseKinematics(_ArticulusSimdProblem):
    """ik: the damped least-squares iterations forward with frame_kinematics and frame_jacobian,
    then backward through the solves, the errors and the world-aligned Jacobians with
    frame_kinematics_vjp and frame_jacobian_vjp. The linear algebra is batched NumPy, robots
    first: rotations (robots, frames, 3, 3), Jacobians (robots, frames, 6, nv)."""

    def __init__(self, model_name, robots, precision, inputs, info):
        super().__init__(model_name, robots, precision, ik_frames=True)
        self.frames = spec.ik_frame_indices(self.model)
        cast = lambda x: np.ascontiguousarray(x, dtype=self.dtype)
        self.q0 = self.as_batch_last(inputs.q)
        self.target_p, self.target_r = cast(inputs.target_p), cast(inputs.target_r)
        self.goal = self.as_batch_last(inputs.q_goal[:, 7:])
        rows = 6 * len(self.frames)
        self.damping = (spec.IK_DAMPING * np.eye(rows)).astype(self.dtype)

    def _frames(self, q):
        """World rotations and positions, and local Jacobians, rows angular first."""
        batch, ws = self.batch, self.workspace
        pose = np.moveaxis(np.asarray(batch.frame_kinematics(ws, q, self.frames)[0]), -1, 0)
        rotation = pose[..., :9].reshape(self.robots, -1, 3, 3)
        batch.compute_jacobians(ws, q)
        local = np.stack([np.moveaxis(np.asarray(batch.frame_jacobian(ws, frame)), -1, 0)
                          for frame in self.frames], 1)
        return rotation, pose[..., 9:], local

    def run(self):
        robots, nv = self.robots, self.model.nv
        q, history = self.q0, []
        for _ in range(spec.IK_ITERATIONS):
            rotation, position, local = self._frames(q)
            # World-aligned rows [linear; angular], the error's order.
            jac = np.concatenate([rotation @ local[:, :, 3:], rotation @ local[:, :, :3]], 2)
            jac = jac.reshape(robots, -1, nv)
            relative = self.target_r @ np.swapaxes(rotation, -1, -2)
            error = np.concatenate([self.target_p - position,
                                    0.5 * _vee_antisymmetric(relative)], -1).reshape(robots, -1)
            system = jac @ np.swapaxes(jac, 1, 2) + self.damping
            step = np.linalg.solve(system, error[..., None])[..., 0]
            dq = np.ascontiguousarray((np.swapaxes(jac, 1, 2) @ step[..., None])[..., 0].T)
            history.append((q, rotation, local, jac, system, step, dq))
            q = np.asarray(self.batch.integrate(self.workspace, q, dq, 1.0))
        # Backward from loss = |q_joints - goal|^2.
        q_bar = np.zeros((nv, robots), self.dtype)
        q_bar[6:] = 2.0 * (q[7:] - self.goal)
        target_p_bar = np.zeros_like(self.target_p)
        target_r_bar = np.zeros_like(self.target_r)
        frames = len(self.frames)
        for q_k, rotation, local, jac, system, step, dq in reversed(history):
            q_bar, dq_bar = self.integrate_vjp(dq[:6], q_bar)
            dq_bar = np.ascontiguousarray(dq_bar.T)                       # (robots, nv)
            # dq = J^T step, step = A^-1 e, A = J J^T + damping (symmetric).
            jac_bar = step[:, :, None] * dq_bar[:, None, :]
            error_bar = np.linalg.solve(system, (jac @ dq_bar[..., None]))[..., 0]
            system_bar = -error_bar[:, :, None] * step[:, None, :]
            jac_bar += (system_bar + np.swapaxes(system_bar, 1, 2)) @ jac
            # The errors: e_lin = p_target - p, e_ang = vee_skew(R_target R^T).
            error_bar = error_bar.reshape(robots, frames, 6)
            target_p_bar += error_bar[..., :3]
            position_bar = -error_bar[..., :3]
            relative_bar = 0.5 * _hat(error_bar[..., 3:])
            target_r_bar += relative_bar @ rotation
            rotation_bar = np.swapaxes(relative_bar, -1, -2) @ self.target_r
            # The world-aligned Jacobian: [R J_linear; R J_angular] of the local one.
            jac_bar = jac_bar.reshape(robots, frames, 6, nv)
            linear_bar, angular_bar = jac_bar[:, :, :3], jac_bar[:, :, 3:]
            rotation_bar += (linear_bar @ np.swapaxes(local[:, :, 3:], -1, -2)
                             + angular_bar @ np.swapaxes(local[:, :, :3], -1, -2))
            rotation_t = np.swapaxes(rotation, -1, -2)
            local_bar = np.concatenate([rotation_t @ angular_bar, rotation_t @ linear_bar], 2)
            for index, frame in enumerate(self.frames):
                q_bar += self.batch.frame_jacobian_vjp(
                    self.workspace, q_k, frame, self.as_batch_last(local_bar[:, index]))
            # The poses: a local twist (theta, u) moves R by R [theta]x and p by R u.
            pose_bar = np.concatenate([_vee_antisymmetric(rotation_t @ rotation_bar),
                                       (rotation_t @ position_bar[..., None])[..., 0]], -1)
            q_bar += self.batch.frame_kinematics_vjp(self.workspace, q_k, self.frames,
                                                     pose_bar=self.as_batch_last(pose_bar))[0]
        # R_target = exp(theta) R_goal at theta = 0.
        grad_theta = _vee_antisymmetric(target_r_bar @ np.swapaxes(self.target_r, -1, -2))
        return q, target_p_bar, grad_theta

    def outputs(self, result):
        q, grad_p, grad_theta = result
        return {"q": q.T.astype(np.float64), "grad_p": grad_p.astype(np.float64),
                "grad_theta": grad_theta.astype(np.float64)}


# ---- trajectory optimization ----------------------------------------------------------------


class Trajopt:
    """Subclasses set `lib.name` and implement `run`, returning the library's outputs, and
    `canonical`, converting them to {name: (robots, ...) array} in the canonical layout."""

    mode = "end-to-end"

    def outputs(self, result):
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.canonical(result).items()}


def _named(name):
    return type("Lib", (), {"name": name})


class ArticulusTrajopt(Trajopt):
    def __init__(self, problem, model_name, robots, precision, device, inputs):
        import articulus
        self.problem, self.device = problem, device
        self.dtype = np.float32 if precision == "float" else np.float64
        model = spec.load_articulus(articulus, model_name, precision)
        self.lib = _named("Articulus")
        as_batch_last = lambda x: np.ascontiguousarray(x.T.astype(self.dtype))
        self.q, self.v = as_batch_last(inputs.q), as_batch_last(inputs.v)
        self.x = as_batch_last(inputs.tau if problem == "trajopt_fd" else inputs.a)
        if device == "cpu":
            self.ns = articulus.batch
            workspace_type = (self.ns.BatchWorkspace if precision == "double"
                              else self.ns.BatchWorkspace32)
            self.workspace = workspace_type(model, robots, threads=1)
        else:
            self.ns = articulus.cuda
            device_model = (self.ns.DeviceModel if precision == "double"
                            else self.ns.DeviceModel32)(model)
            self.batch = (self.ns.Batch if precision == "double" else self.ns.Batch32)(
                device_model, model, robots)
            self._device_model = device_model

    def run(self):
        ns = self.ns
        if self.device == "cpu":
            if self.problem == "trajopt_fd":
                return ns.aba_derivatives(self.workspace, self.q, self.v, self.x)
            tau = ns.rnea(self.workspace, self.q, self.v, self.x)
            dq, dv = ns.rnea_derivatives(self.workspace, self.q, self.v, self.x)
            return tau, dq, dv, ns.crba(self.workspace, self.q)
        if self.problem == "trajopt_fd":
            self.batch.upload(q=self.q, v=self.v, tau=self.x)
            return ns.aba_derivatives(self.batch)
        self.batch.upload(q=self.q, v=self.v, a=self.x)
        dq, dv = ns.rnea_derivatives(self.batch)
        mass = ns.crba(self.batch)
        tau = ns.rnea(self.batch)
        return tau, dq, dv, mass

    def canonical(self, result):
        last = lambda x: np.moveaxis(np.asarray(x), -1, 0)
        if self.problem == "trajopt_fd":
            dq, dv, dtau, a = result
            return {"x": last(a), "dq": last(dq), "dv": last(dv), "dx": last(dtau)}
        tau, dq, dv, mass = result
        return {"x": last(tau), "dq": last(dq), "dv": last(dv), "dx": last(mass)}


class ArticulusResidentTrajopt(Trajopt):
    """The same iteration on inputs already on the device, as PyTorch tensors, results left there:
    upload_cuda, then the dense *_cuda calls writing into preallocated out= tensors."""

    mode = "device-resident"

    def __init__(self, problem, model_name, robots, precision, inputs):
        import articulus
        import torch
        self.torch, self.cu, self.problem = torch, articulus.cuda, problem
        model = spec.load_articulus(articulus, model_name, precision)
        self.lib = _named("Articulus")
        dtype = torch.float32 if precision == "float" else torch.float64
        tensor = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=dtype, device="cuda")
        self.q, self.v = tensor(inputs.q), tensor(inputs.v)
        self.x = tensor(inputs.tau if problem == "trajopt_fd" else inputs.a)
        float32 = precision == "float"
        device_model = (self.cu.DeviceModel32 if float32 else self.cu.DeviceModel)(model)
        self.batch = (self.cu.Batch32 if float32 else self.cu.Batch)(device_model, model, robots)
        self._device_model = device_model
        nv = model.nv
        matrix = lambda: torch.empty(robots, nv * nv, dtype=dtype, device="cuda")
        self.out = (matrix(), matrix(), matrix(), torch.empty(robots, nv, dtype=dtype, device="cuda"))

    def run(self):
        cu, out = self.cu, self.out
        if self.problem == "trajopt_fd":
            self.batch.upload_cuda(q=self.q, v=self.v, tau=self.x)
            cu.aba_derivatives_cuda(self.batch, out=out)       # (da/dq, da/dv, da/dtau, a)
        else:
            self.batch.upload_cuda(q=self.q, v=self.v, a=self.x)
            cu.rnea_cuda(self.batch, out=out[3])
            cu.rnea_derivatives_cuda(self.batch, out=(out[0], out[1]))
            cu.crba_cuda(self.batch, out=out[2])
        self.torch.cuda.synchronize()
        return out

    def canonical(self, result):
        dq, dv, dx, x = (t.double().cpu().numpy() for t in result)
        robots, nv = x.shape
        square = lambda m: m.reshape(robots, nv, nv)
        return {"x": x, "dq": square(dq), "dv": square(dv), "dx": square(dx)}


def make_trajopt(library, problem, model_name, robots, precision, device, inputs, not_supported,
                 resident=False):
    if resident and device != "cuda":
        raise not_supported("device-resident inputs and outputs are a CUDA mode")
    if library == "articulus":
        if resident:
            return ArticulusResidentTrajopt(problem, model_name, robots, precision, inputs)
        return ArticulusTrajopt(problem, model_name, robots, precision, device, inputs)
    if library == "frax":
        from . import frax_impl
        return frax_impl.Trajopt(problem, model_name, robots, precision, device, inputs, resident)
    from . import torch_impl
    if library == "grid":
        if device == "cpu":
            raise not_supported("GRiD runs on CUDA only")
        return torch_impl.GridTrajopt(problem, model_name, robots, precision, device, inputs,
                                      resident)
    if resident:
        raise not_supported("Bard's autograd does not differentiate ABA or RNEA with respect to q")
    return torch_impl.BardTrajopt(problem, model_name, robots, precision, device, inputs)
