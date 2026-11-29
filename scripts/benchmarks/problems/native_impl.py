"""Articulus's native (NumPy) batch paths, and the trajectory-optimization problems of every
library.

The CPU problems run on articulus.batch (scheme "simd": packed SIMD on `threads` threads) or on
the benchmarks' private module _articulus_loops (scheme "loop": every robot through the scalar
algorithms, one workspace per thread, as the C++ CPU-<N>T rows), the same functions by name;
their backward passes are written out by hand from the library's VJPs: no autograd. The trajopt problems run a solver's
iteration: the knots' states go in, the dynamics and their dense derivatives come out, in each
library's own layout (converted to the canonical one untimed); on CUDA from host inputs to host
outputs (end-to-end) or on device-resident inputs with the results left there (compute).
"""

from __future__ import annotations

import concurrent.futures

import numpy as np

from . import spec


def _named(name):
    return type("Lib", (), {"name": name})


def batch_namespace(articulus, scheme: str, precision: str):
    """(functions, workspace type) of a CPU scheme."""
    if scheme == "loop":
        import _articulus_loops as loops
        return loops, (loops.LoopWorkspace if precision == "double" else loops.LoopWorkspace32)
    batch = articulus.batch
    return batch, (batch.BatchWorkspace if precision == "double" else batch.BatchWorkspace32)


class _ArticulusSimdProblem:
    """A problem on articulus.batch: arrays (robots, dim), the batch's layout."""

    def __init__(self, problem, model_name, robots, precision, threads, scheme, sites=()):
        import articulus
        self.articulus, self.scheme = articulus, scheme
        self.batch, workspace_type = batch_namespace(articulus, scheme, precision)
        self.dtype = np.float32 if precision == "float" else np.float64
        self.floating = spec.floating_base(problem, model_name)
        self.model = spec.load_articulus(articulus, model_name, self.floating, precision, sites)
        self.workspace = workspace_type(self.model, robots, threads)
        self.robots = robots
        self.lib = _named("Articulus")

    def rows(self, x):
        return np.ascontiguousarray(x, dtype=self.dtype)


class ArticulusSimdSimulation(_ArticulusSimdProblem):
    """sim / sim_dr: batch.step (aba, then integrate) under a NumPy PD controller; sim_dr with
    per-robot inertias uploaded to the workspace."""

    def __init__(self, problem, model_name, robots, precision, threads, scheme, inputs,
                 info):
        super().__init__(problem, model_name, robots, precision, threads, scheme)
        self.q0, self.v0 = self.rows(inputs.q), self.rows(inputs.v)
        self.target = self.rows(inputs.q_target)
        self.kp = info.kp.astype(self.dtype)
        self.kd = info.kd.astype(self.dtype)
        self.jq, self.jv = info.jq, info.jv
        if inputs.scale is not None:
            self._upload(inputs.scale)

    def _upload(self, scale):
        bodies = range(self.model.num_bodies)
        mass = np.array([self.model.inertia(b).mass for b in bodies])
        com = np.array([self.model.inertia(b).com for b in bodies])
        rot = np.array([self.model.inertia(b).inertia_com for b in bodies])
        full = np.concatenate([np.ones((self.robots, 1)), scale], axis=1)  # (robots, bodies)
        cast = lambda x: np.ascontiguousarray(x.astype(self.dtype))
        self.workspace.upload_inertias(
            cast(full * mass),
            cast(np.broadcast_to(com, (self.robots,) + com.shape)),
            cast(full[:, :, None, None] * rot))

    def run(self):
        q, v = self.q0, self.v0
        tau = np.zeros_like(v)
        for _ in range(spec.SIM_STEPS):
            tau[:, self.jv:] = self.kp * (self.target - q[:, self.jq:]) - self.kd * v[:, self.jv:]
            q, v = self.batch.step(self.workspace, q, v, tau, spec.DT)
        return np.asarray(q), np.asarray(v)

    def outputs(self, result):
        q, v = result
        return {"q": q.astype(np.float64), "v": v.astype(np.float64)}


def contact_kind(articulus, name: str):
    return (articulus.ContactKind.POINT if spec.CONTACT_KIND[name] == "point"
            else articulus.ContactKind.WRENCH)


class ArticulusSimdContactSimulation(_ArticulusSimdProblem):
    """sim_contacts: batch.constrained_step (constrained_aba with a Baumgarte velocity term,
    warm-started from the previous step's forces) under the PD controller."""

    def __init__(self, problem, model_name, robots, precision, threads, scheme, inputs,
                 info):
        sites = spec.CONTACT_SITES[model_name]
        super().__init__(problem, model_name, robots, precision, threads, scheme, sites=sites)
        articulus = self.articulus
        kind = contact_kind(articulus, model_name)
        self.contacts = (articulus.ContactSet if precision == "double"
                         else articulus.ContactSet32)(
            self.model, [(frame, kind) for frame in spec.site_frames(self.model, sites)])
        self.settings = articulus.ConstraintSettings(Kd=spec.CONTACT_KD)
        self.q0, self.v0 = self.rows(inputs.q), self.rows(inputs.v)
        self.target = self.rows(inputs.q_target)
        self.kp, self.kd = info.kp.astype(self.dtype), info.kd.astype(self.dtype)

    def run(self):
        q, v, guess = self.q0, self.v0, None
        tau = np.zeros_like(v)
        for _ in range(spec.SIM_STEPS):
            tau[:, 6:] = self.kp * (self.target - q[:, 7:]) - self.kd * v[:, 6:]
            q, v, guess = self.batch.constrained_step(
                self.workspace, self.contacts, q, v, tau, spec.DT, settings=self.settings,
                lambda_guess=guess)[:3]
        return np.asarray(q), np.asarray(v), np.asarray(guess)

    def outputs(self, result):
        q, v, forces = result
        return {"q": q.astype(np.float64), "v": v.astype(np.float64),
                "lambda": forces.astype(np.float64)}


class ArticulusSimdBptt(_ArticulusSimdProblem):
    """bptt: the rollout forward with batch.step, then backward with batch.step_vjp."""

    def __init__(self, problem, model_name, robots, precision, threads, scheme, inputs,
                 info):
        super().__init__(problem, model_name, robots, precision, threads, scheme)
        self.q0, self.v0 = self.rows(inputs.q), self.rows(inputs.v)
        self.target = self.rows(inputs.q_target)
        self.jq, self.jv = info.jq, info.jv
        self.control_scale = (spec.BPTT_CONTROL_SCALE * info.inertia).astype(self.dtype)

    def loss_and_grad(self, u):
        batch, ws, nv = self.batch, self.workspace, self.model.nv
        steps, dt, jq, jv = spec.BPTT_STEPS, spec.DT, self.jq, self.jv
        q, v = self.q0, self.v0
        states, loss = [], 0.0
        for k in range(steps):
            tau = np.zeros((self.robots, nv), self.dtype)
            tau[:, jv:] = self.control_scale * u[k]
            q_next, v_next = (np.asarray(x) for x in batch.step(ws, q, v, tau, dt))
            states.append((q, v, tau, v_next, q_next))
            loss += float(((q_next[:, jq:] - self.target) ** 2).sum())
            q, v = q_next, v_next
        loss = loss / steps + spec.BPTT_EFFORT_WEIGHT * float((u * u).sum())
        # Backward, from the last step: the cotangents of the state after step k, q's in the
        # tangent space.
        q_bar = np.zeros((self.robots, nv), self.dtype)
        v_bar = np.zeros_like(q_bar)
        u_bar = 2.0 * spec.BPTT_EFFORT_WEIGHT * u
        for k in reversed(range(steps)):
            q_k, v_k, tau, v_next, q_next = states[k]
            q_bar[:, jv:] += (2.0 / steps) * (q_next[:, jq:] - self.target)
            q_bar, v_bar, tau_bar = (np.asarray(x) for x in batch.step_vjp(
                ws, q_k, v_k, tau, dt, v_next, q_next_bar=self.rows(q_bar),
                v_next_bar=self.rows(v_bar)))
            u_bar[k] += self.control_scale * tau_bar[:, jv:]
        return loss, u_bar

    def run(self):
        u = np.zeros((spec.BPTT_STEPS, self.robots, self.model.nv - self.jv), self.dtype)
        losses = []
        for _ in range(spec.BPTT_ITERATIONS):
            loss, grad = self.loss_and_grad(u)
            u = u - self.dtype(spec.BPTT_LEARNING_RATE) * grad
            losses.append(loss)
        return np.array(losses), u

    def outputs(self, result):
        losses, u = result
        return {"loss": losses.astype(np.float64), "u": np.swapaxes(u, 0, 1).astype(np.float64)}


# Index assignments rather than np.stack: at small batches each NumPy call is the cost.
def _hat(w):
    """(..., 3) -> (..., 3, 3) skew matrices."""
    m = np.zeros(w.shape + (3,), w.dtype)
    m[..., 0, 1], m[..., 0, 2], m[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    m[..., 1, 0], m[..., 2, 0], m[..., 2, 1] = w[..., 2], -w[..., 1], w[..., 0]
    return m


_VEE_PLUS, _VEE_MINUS = ([2, 0, 1], [1, 2, 0]), ([1, 2, 0], [2, 0, 1])


def _vee_antisymmetric(m):
    """vee(m - m^T) for (..., 3, 3)."""
    return m[..., _VEE_PLUS[0], _VEE_PLUS[1]] - m[..., _VEE_MINUS[0], _VEE_MINUS[1]]


def _t(m):
    return np.swapaxes(m, -1, -2)


class ArticulusSimdInverseKinematics(_ArticulusSimdProblem):
    """ik: the damped least-squares iterations forward with frame_kinematics and frame_jacobian,
    then backward through the solves, the errors and the world-aligned Jacobians with
    frame_kinematics_vjp, frame_jacobian_vjp and integrate_vjp. The linear algebra is batched
    NumPy, robots first: rotations (robots, frames, 3, 3), Jacobians (robots, frames, 6, nv)."""

    def __init__(self, problem, model_name, robots, precision, threads, scheme, inputs,
                 info):
        rows = 6 * len(spec.IK_SITES[model_name])
        # NumPy's batched linalg.solve / matmul loop serially over the batch axis on one thread,
        # so for larger threaded batches we split the batch across worker threads that each run
        # the full forward+backward IK loop on their own 1-thread workspace in a single barrier.
        # Below ~4096 (robots * rows) per worker, Python GIL contention outweighs parallelism.
        width = 4 if precision == "double" else 8
        n_packs = (robots + width - 1) // width
        eff_workers = min(threads, n_packs, max(1, (robots * rows) // 4096)) if threads > 1 else 1
        super().__init__(problem, model_name, robots, precision,
                         1 if eff_workers > 1 else threads, scheme,
                         sites=spec.IK_SITES[model_name])
        self.frames = spec.site_frames(self.model, spec.IK_SITES[model_name])
        cast = lambda x: np.ascontiguousarray(x, dtype=self.dtype)
        self.q0 = self.rows(inputs.q)
        self.target_p, self.target_r = cast(inputs.target_p), cast(inputs.target_r)
        self.jq, self.jv = info.jq, info.jv
        self.goal = self.rows(inputs.q_goal[:, info.jq:])
        self.damping = (spec.IK_DAMPING * np.eye(rows)).astype(self.dtype)
        self._chunks = None
        self._pool = None
        if eff_workers > 1:
            _, ws_type = batch_namespace(self.articulus, scheme, precision)
            bounds = [min(robots, int(b) * width)
                      for b in np.linspace(0, n_packs, eff_workers + 1, dtype=int)]
            bounds[-1] = robots
            self._chunks = []
            for a, b in zip(bounds[:-1], bounds[1:]):
                if b > a:
                    s = slice(a, b)
                    self._chunks.append((
                        s,
                        ws_type(self.model, b - a, 1),
                        np.ascontiguousarray(self.q0[s]),
                        np.ascontiguousarray(self.target_p[s]),
                        np.ascontiguousarray(self.target_r[s]),
                        np.ascontiguousarray(self.goal[s]),
                    ))
            self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(self._chunks))

    def _frames(self, ws, q):
        """World rotations and positions, and local Jacobians, rows angular first."""
        batch = self.batch
        if self.scheme == "loop":
            pose, local = batch.frame_poses_and_jacobians(ws, q, self.frames)
        else:
            pose = np.asarray(batch.frame_kinematics(ws, q, self.frames)[0])
            batch.compute_jacobians(ws, q)
            local = np.stack([np.asarray(batch.frame_jacobian(ws, frame))
                              for frame in self.frames], 1)
        rotation = pose[..., :9].reshape(q.shape[0], -1, 3, 3)        # pose (robots, frames, 12)
        return rotation, pose[..., 9:], local

    def _run_slice(self, ws, q0, target_p, target_r, goal):
        robots, nv, batch = q0.shape[0], self.model.nv, self.batch
        frames = len(self.frames)
        q, history = q0, []
        for _ in range(spec.IK_ITERATIONS):
            rotation, position, local = self._frames(ws, q)
            # World-aligned rows [linear; angular], the error's order.
            jac = np.empty((robots, frames, 6, nv), self.dtype)
            np.matmul(rotation, local[:, :, 3:], out=jac[:, :, :3])
            np.matmul(rotation, local[:, :, :3], out=jac[:, :, 3:])
            jac = jac.reshape(robots, -1, nv)
            error = np.empty((robots, frames, 6), self.dtype)
            np.subtract(target_p, position, out=error[..., :3])
            error[..., 3:] = 0.5 * _vee_antisymmetric(target_r @ _t(rotation))
            # Two solves with A = J J^T + damping (here and in the backward pass) cost less than
            # NumPy's batched inverse, or a Cholesky factor and SciPy's triangular solves.
            system = jac @ _t(jac) + self.damping
            step = np.linalg.solve(system, error.reshape(robots, -1, 1))[..., 0]
            dq = np.einsum("rin,ri->rn", jac, step)
            history.append((q, rotation, local, jac, system, step, dq))
            q = np.asarray(batch.integrate(ws, q, dq, 1.0))
        # Backward from loss = |q_joints - goal|^2.
        q_bar = np.zeros((robots, nv), self.dtype)
        q_bar[:, self.jv:] = 2.0 * (q[:, self.jq:] - goal)
        target_p_bar = np.zeros_like(target_p)
        target_r_bar = np.zeros_like(target_r)
        for q_k, rotation, local, jac, system, step, dq in reversed(history):
            q_bar, dq_bar = (np.asarray(x) for x in batch.integrate_vjp(
                ws, q_k, dq, 1.0, self.rows(q_bar)))
            # dq = J^T step, step = A^-1 e (A symmetric): e_bar = A^-1 J dq_bar, and A_bar =
            # -e_bar step^T contributes (A_bar + A_bar^T) J = -(e_bar dq^T + step (J^T e_bar)^T)
            # to J_bar, so J_bar = step u^T - e_bar dq^T with u = dq_bar - J^T e_bar: rank two,
            # never formed; what it feeds below is built from these vectors.
            error_bar = np.linalg.solve(system, jac @ dq_bar[..., None])[..., 0]
            vectors = np.empty((robots, 2, nv), self.dtype)            # [u; dq]
            np.subtract(dq_bar, np.einsum("rin,ri->rn", jac, error_bar), out=vectors[:, 0])
            vectors[:, 1] = dq
            error_bar = error_bar.reshape(robots, frames, 6)
            # The errors: e_lin = p_target - p, e_ang = vee_skew(R_target R^T).
            target_p_bar += error_bar[..., :3]
            relative_bar = 0.5 * _hat(error_bar[..., 3:])
            target_r_bar += relative_bar @ rotation
            # The world-aligned Jacobian [R J_linear; R J_angular] of the local one (rows
            # angular first): J_bar's blocks are s u^T - e dq^T with s, e the blocks of step and
            # e_bar, so R^T J_bar (the local cotangent) is (R^T s) u^T - (R^T e) dq^T, and
            # J_bar J_local^T is s (J_local u)^T - e (J_local dq)^T.
            blocks = np.empty((robots, frames, 2, 3, 2), self.dtype)   # [linear; angular]
            blocks[..., 0] = step.reshape(robots, frames, 2, 3)
            np.negative(error_bar.reshape(robots, frames, 2, 3), out=blocks[..., 1])
            rotated = _t(rotation)[:, :, None] @ blocks                  # (r, f, 2, 3, 2)
            local_bar = (rotated[:, :, ::-1].reshape(robots, frames, 6, 2)
                         @ vectors[:, None])                             # (r, f, 6, nv)
            for index, frame in enumerate(self.frames):
                q_bar += batch.frame_jacobian_vjp(ws, q_k, frame, local_bar[:, index])
            moved = local @ _t(vectors)[:, None]                         # (r, f, 6, 2)
            moved = moved.reshape(robots, frames, 2, 3, 2)[:, :, ::-1]   # [linear; angular]
            rotation_bar = (relative_bar @ target_r).__neg__() + np.einsum(
                "rfbik,rfbjk->rfij", blocks, moved)
            # The poses: a local twist (theta, u) moves R by R [theta]x and p by R u.
            rotation_t = _t(rotation)
            pose_bar = np.concatenate([_vee_antisymmetric(rotation_t @ rotation_bar),
                                       (rotation_t @ -error_bar[..., :3, None])[..., 0]], -1)
            q_bar += batch.frame_kinematics_vjp(ws, q_k, self.frames,
                                                pose_bar=self.rows(pose_bar))[0]
        # R_target = exp(theta) R_goal at theta = 0.
        grad_theta = _vee_antisymmetric(target_r_bar @ _t(target_r))
        return q, target_p_bar, grad_theta

    def run(self):
        if self._pool is None:
            return self._run_slice(self.workspace, self.q0, self.target_p, self.target_r,
                                   self.goal)
        q_out = np.empty_like(self.q0)
        p_bar_out = np.empty_like(self.target_p)
        theta_out = np.empty_like(self.target_p)

        def work(chunk):
            s, ws, q0, tp, tr, goal = chunk
            q_out[s], p_bar_out[s], theta_out[s] = self._run_slice(ws, q0, tp, tr, goal)

        list(self._pool.map(work, self._chunks))
        return q_out, p_bar_out, theta_out

    def __del__(self):
        pool = getattr(self, "_pool", None)
        if pool is not None:
            pool.shutdown(wait=False)

    def outputs(self, result):
        q, grad_p, grad_theta = result
        return {"q": q.astype(np.float64), "grad_p": grad_p.astype(np.float64),
                "grad_theta": grad_theta.astype(np.float64)}


SIMD_PROBLEMS = {"sim": ArticulusSimdSimulation, "sim_dr": ArticulusSimdSimulation,
                 "sim_contacts": ArticulusSimdContactSimulation, "bptt": ArticulusSimdBptt,
                 "ik": ArticulusSimdInverseKinematics}


# ---- trajectory optimization ----------------------------------------------------------------


class Trajopt:
    """Subclasses set `lib.name` and implement `run`, returning the library's outputs, and
    `canonical`, converting them to {name: (robots, ...) array} in the canonical layout."""

    mode = "compute"

    def outputs(self, result):
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.canonical(result).items()}


class ArticulusTrajopt(Trajopt):
    """On the CPU: articulus.batch; on CUDA (end-to-end): a cuda.Batch, uploaded from the host
    and downloaded by every call."""

    def __init__(self, problem, model_name, robots, precision, device, threads, scheme, inputs):
        import articulus
        self.problem, self.device = problem, device
        self.dtype = np.float32 if precision == "float" else np.float64
        model = spec.load_articulus(articulus, model_name, spec.floating_base(problem, model_name),
                                    precision)
        self.lib = _named("Articulus")
        rows = lambda x: np.ascontiguousarray(x, dtype=self.dtype)
        self.q, self.v = rows(inputs.q), rows(inputs.v)
        self.x = rows(inputs.tau if problem == "trajopt_fd" else inputs.a)
        if device == "cpu":
            self.ns, workspace_type = batch_namespace(articulus, scheme, precision)
            self.workspace = workspace_type(model, robots, threads)
        else:
            self.mode = "end-to-end"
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
        if self.problem == "trajopt_fd":
            dq, dv, dtau, a = result
            return {"x": a, "dq": dq, "dv": dv, "dx": dtau}
        tau, dq, dv, mass = result
        return {"x": tau, "dq": dq, "dv": dv, "dx": mass}


class ArticulusResidentTrajopt(Trajopt):
    """The same iteration on inputs already on the device, as PyTorch tensors, results left there:
    the dense *_cuda calls given the DeviceModel and the input tensors (read in place) writing
    into preallocated out= tensors, with no copy in or out."""

    def __init__(self, problem, model_name, robots, precision, inputs):
        import articulus
        import torch
        self.torch, self.cu, self.problem = torch, articulus.cuda, problem
        model = spec.load_articulus(articulus, model_name, spec.floating_base(problem, model_name),
                                    precision)
        self.lib = _named("Articulus")
        dtype = torch.float32 if precision == "float" else torch.float64
        tensor = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=dtype, device="cuda")
        self.q, self.v = tensor(inputs.q), tensor(inputs.v)
        self.x = tensor(inputs.tau if problem == "trajopt_fd" else inputs.a)
        float32 = precision == "float"
        device_model = (self.cu.DeviceModel32 if float32 else self.cu.DeviceModel)(model)
        self._device_model = device_model
        nv = model.nv
        matrix = lambda: torch.empty(robots, nv * nv, dtype=dtype, device="cuda")
        self.out = (matrix(), matrix(), matrix(), torch.empty(robots, nv, dtype=dtype, device="cuda"))

    def run(self):
        cu, out = self.cu, self.out
        model, q, v, x = self._device_model, self.q, self.v, self.x
        if self.problem == "trajopt_fd":
            cu.aba_derivatives_cuda(model, q, v, x, out=out)   # (da/dq, da/dv, da/dtau, a)
        else:
            cu.rnea_cuda(model, q, v, x, out=out[3])
            cu.rnea_derivatives_cuda(model, q, v, x, out=(out[0], out[1]))
            cu.crba_cuda(model, q, out=out[2])
        self.torch.cuda.synchronize()
        return out

    def canonical(self, result):
        dq, dv, dx, x = (t.double().cpu().numpy() for t in result)
        robots, nv = x.shape
        square = lambda m: m.reshape(robots, nv, nv)
        return {"x": x, "dq": square(dq), "dv": square(dv), "dx": square(dx)}


def make_trajopt(library, problem, model_name, robots, precision, device, threads, scheme,
                 inputs, resident):
    """`resident`: CUDA's compute mode (inputs on the device, results left there)."""
    if library == "articulus":
        if resident:
            return ArticulusResidentTrajopt(problem, model_name, robots, precision, inputs)
        return ArticulusTrajopt(problem, model_name, robots, precision, device, threads, scheme,
                                inputs)
    if library == "pinocchio":
        from . import pinocchio_impl
        return pinocchio_impl.Trajopt(problem, model_name, robots, threads, inputs)
    if library == "frax":
        from . import frax_impl
        return frax_impl.Trajopt(problem, model_name, robots, precision, device, inputs, resident)
    from . import torch_impl
    if library == "grid":
        return torch_impl.GridTrajopt(problem, model_name, robots, precision, device, inputs,
                                      resident)
    return torch_impl.BardTrajopt(problem, model_name, robots, precision, device, inputs, resident)
