"""Whole-problem benchmarks in JAX using `articulus.jax` (XLA FFI on CPU SIMD or CUDA).

All seven problems (`sim`, `sim_contacts`, `sim_dr`, `trajopt_fd`, `trajopt_id`, `bptt`, `ik`)
are compiled end-to-end with `jax.jit` and `jax.lax.scan`, calling Articulus's batched C++ SIMD
(with `threads` threads) or CUDA (with XLA GPU command buffers / CUDA graphs) FFI kernels.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import spec


def _skew(w):
    zero = jnp.zeros_like(w[..., 0])
    return jnp.stack(
        [
            jnp.stack([zero, -w[..., 2], w[..., 1]], axis=-1),
            jnp.stack([w[..., 2], zero, -w[..., 0]], axis=-1),
            jnp.stack([-w[..., 1], w[..., 0], zero], axis=-1),
        ],
        axis=-2,
    )


def _rotation_exp(theta):
    """Rodrigues map, (..., 3) -> (..., 3, 3), with safe small-angle branch for AD."""
    angle2 = jnp.sum(theta * theta, axis=-1, keepdims=True)[..., None]
    small = angle2 < 1e-8
    safe2 = jnp.where(small, jnp.ones_like(angle2), angle2)
    angle = jnp.sqrt(safe2)
    k = _skew(theta)
    a = jnp.where(small, 1.0 - angle2 / 6.0, jnp.sin(angle) / angle)
    b = jnp.where(small, 0.5 - angle2 / 24.0, (1.0 - jnp.cos(angle)) / safe2)
    eye = jnp.eye(3, dtype=theta.dtype)
    return eye + a * k + b * (k @ k)


class ArticulusJax:
    name = "articulus-jax"

    def __init__(self, articulus, problem, model_name, robots, precision, device, threads=1):
        jax.config.update("jax_enable_x64", precision == "double")
        import articulus.jax as aj

        self.articulus = articulus
        self.aj = aj
        self.problem = problem
        self.model_name = model_name
        self.robots = robots
        self.precision = precision
        self.dtype = np.float32 if precision == "float" else np.float64
        self.device_kind = device
        try:
            self.devices = jax.devices("gpu" if device == "cuda" else "cpu")
        except RuntimeError as error:
            raise RuntimeError(f"JAX has no {device} device") from error
        self.device = self.devices[0]
        if device == "cpu" and threads > 1 and robots > 1 and len(self.devices) >= 2:
            self.shards = min(threads, robots, len(self.devices))
            self.threads = 1
            self.mesh = jax.sharding.Mesh(np.array(self.devices[:self.shards]), ("batch",))
        else:
            self.shards = 1
            self.threads = threads if device == "cpu" else 1
            self.mesh = None

        self.floating = spec.floating_base(problem, model_name)
        self.info = spec.model_info(articulus, model_name, self.floating)
        sites = ()
        if problem == "ik":
            sites = spec.IK_SITES[model_name]
        elif problem == "sim_contacts":
            sites = spec.CONTACT_SITES[model_name]

        self.model = spec.load_articulus(articulus, model_name, self.floating, precision, sites)
        self.frame_ids = spec.site_frames(self.model, sites)
        self.contacts = None
        self.settings = None
        if problem == "sim_contacts":
            from .native_impl import contact_kind

            kind = contact_kind(articulus, model_name)
            cls = articulus.ContactSet if precision == "double" else articulus.ContactSet32
            self.contacts = cls(self.model, [(frame, kind) for frame in self.frame_ids])
            self.settings = articulus.ConstraintSettings(Kd=spec.CONTACT_KD)
        self.lwa = articulus.ReferenceFrame.LOCAL_WORLD_ALIGNED

    def put(self, x: np.ndarray):
        arr = np.ascontiguousarray(x, dtype=self.dtype)
        if self.shards == 1:
            return jax.device_put(arr, self.device)
        padded = -(-self.robots // self.shards) * self.shards
        if padded != arr.shape[0]:
            arr = np.concatenate([arr, np.repeat(arr[-1:], padded - arr.shape[0], axis=0)])
        partition = jax.sharding.PartitionSpec("batch", *([None] * (arr.ndim - 1)))
        return jax.device_put(arr, jax.sharding.NamedSharding(self.mesh, partition))

    def host(self, x):
        arr = np.asarray(x, dtype=np.float64)
        return arr[:self.robots] if self.shards > 1 else arr

    def wrap_q(self, q_arr):
        if not self.floating:
            return q_arr
        return self.aj.Configuration.from_blocks(
            self.model, self.aj.SE3.from_value(q_arr[..., :7]), q_arr[..., 7:]
        )

    def unwrap_q(self, q):
        return q.assemble()[0] if self.floating else q

    def joints(self, q):
        return q.blocks()[1] if self.floating else q


class _Cell:
    """Compiled JAX function on batched inputs; `run(mode)` times compute or end-to-end."""

    mode = "compute"

    def __init__(self, lib: ArticulusJax, fn, host_args, n_outputs: int = 2):
        self.lib = lib
        if lib.shards > 1:
            P = jax.sharding.PartitionSpec
            in_specs = tuple(P("batch") for _ in host_args)
            out_specs = tuple(P("batch") for _ in range(n_outputs))
            self.fn = jax.jit(
                jax.shard_map(
                    fn,
                    mesh=lib.mesh,
                    in_specs=in_specs,
                    out_specs=out_specs,
                    check_vma=False,
                )
            )
        else:
            self.fn = jax.jit(fn)
        self.host_args = [np.ascontiguousarray(x, dtype=lib.dtype) for x in host_args]
        self.args = [lib.put(x) for x in self.host_args]

    def run(self, mode: str = "compute"):
        if mode == "end-to-end":
            placed = [self.lib.put(x) for x in self.host_args]
            result = self.fn(*placed)
            return jax.tree_util.tree_map(np.asarray, result)
        result = self.fn(*self.args)
        jax.block_until_ready(result)
        return result


class Simulation(_Cell):
    def __init__(self, lib: ArticulusJax, inputs, info):
        aj = lib.aj
        m = lib.model
        threads = lib.threads
        kp = jnp.asarray(info.kp, dtype=lib.dtype)
        kd = jnp.asarray(info.kd, dtype=lib.dtype)
        scaled = inputs.scale is not None

        if scaled:
            bodies = range(m.num_bodies)
            nom_mass = np.array([m.inertia(b).mass for b in bodies], dtype=lib.dtype)
            nom_com = np.array([m.inertia(b).com for b in bodies], dtype=lib.dtype)
            nom_rot = np.array([m.inertia(b).inertia_com for b in bodies], dtype=lib.dtype)
            full = np.concatenate(
                [np.ones((lib.robots, 1), dtype=lib.dtype), inputs.scale.astype(lib.dtype)],
                axis=1,
            )
            mass_h = full * nom_mass[None, :]
            com_h = np.broadcast_to(nom_com[None, :, :], (lib.robots, *nom_com.shape)).copy()
            ic_h = full[:, :, None, None] * nom_rot[None, :, :, :]

            def rollout(q, v, target, mass, com, ic):
                params = aj.pack_parameters(
                    m, mass=mass, com=com, inertia_com=ic, threads=threads
                )

                def body(carry, _):
                    q_c, v_c = carry
                    tau = kp * (target - q_c) - kd * v_c
                    qn, vn = aj.step(
                        m, q_c, v_c, tau, spec.DT,
                        params=params, threads=threads,
                    )
                    return (qn, vn), None

                (qf, vf), _ = jax.lax.scan(body, (q, v), None, length=spec.SIM_STEPS)
                return qf, vf

            super().__init__(lib, rollout, (inputs.q, inputs.v, inputs.q_target, mass_h, com_h, ic_h))
        else:
            def rollout(q, v, target):
                def body(carry, _):
                    q_c, v_c = carry
                    tau = kp * (target - q_c) - kd * v_c
                    qn, vn = aj.step(m, q_c, v_c, tau, spec.DT, threads=threads)
                    return (qn, vn), None

                (qf, vf), _ = jax.lax.scan(body, (q, v), None, length=spec.SIM_STEPS)
                return qf, vf

            super().__init__(lib, rollout, (inputs.q, inputs.v, inputs.q_target))

    def outputs(self, result):
        q, v = result
        return {"q": self.lib.host(q), "v": self.lib.host(v)}


class ContactSimulation(_Cell):
    def __init__(self, lib: ArticulusJax, inputs, info):
        aj = lib.aj
        m = lib.model
        contacts = lib.contacts
        settings = lib.settings
        threads = lib.threads
        kp = jnp.asarray(info.kp, dtype=lib.dtype)
        kd = jnp.asarray(info.kd, dtype=lib.dtype)
        force_dim = contacts.force_dimension

        def rollout(q_raw, v, target):
            q0 = lib.wrap_q(q_raw)
            lam0 = jnp.zeros((v.shape[0], force_dim), dtype=v.dtype)
            zeros_base = jnp.zeros((v.shape[0], 6), dtype=v.dtype)

            def body(carry, _):
                q_c, v_c, lam_c = carry
                tau_j = kp * (target - lib.joints(q_c)) - kd * v_c[:, 6:]
                tau = jnp.concatenate([zeros_base, tau_j], axis=-1)
                qn, vn, lam_n = aj.constrained_step(
                    m, contacts, q_c, v_c, tau, spec.DT,
                    settings=settings, lambda_guess=lam_c, threads=threads,
                )
                return (qn, vn, lam_n), None

            (qf, vf, lamf), _ = jax.lax.scan(body, (q0, v, lam0), None, length=spec.SIM_STEPS)
            return lib.unwrap_q(qf), vf, lamf

        super().__init__(lib, rollout, (inputs.q, inputs.v, inputs.q_target), n_outputs=3)

    def outputs(self, result):
        q, v, lam = result
        return {"q": self.lib.host(q), "v": self.lib.host(v), "lambda": self.lib.host(lam)}


class Trajopt(_Cell):
    """Dynamics and analytical dense Jacobians at every knot."""

    def __init__(self, lib: ArticulusJax, problem: str, inputs):
        aj = lib.aj
        m = lib.model
        threads = lib.threads

        if problem == "trajopt_fd":
            def eval_batch(q_raw, v, tau):
                q = lib.wrap_q(q_raw)
                dq_j, dv_j, dt_j, a_val = aj.aba_derivatives(m, q, v, tau, threads=threads)
                return a_val, dq_j, dv_j, dt_j

            other = inputs.tau
        else:
            def eval_batch(q_raw, v, a):
                q = lib.wrap_q(q_raw)
                tau_val = aj.rnea(m, q, v, a, threads=threads)
                dq_j, dv_j, M = aj.rnea_derivatives(
                    m, q, v, a, mass_matrix=True, threads=threads
                )
                return tau_val, dq_j, dv_j, M

            other = inputs.a

        super().__init__(lib, eval_batch, (inputs.q, inputs.v, other), n_outputs=4)

    def outputs(self, result):
        x, dq, dv, dx = result
        return {
            "x": self.lib.host(x),
            "dq": self.lib.host(dq),
            "dv": self.lib.host(dv),
            "dx": self.lib.host(dx),
        }


class Bptt(_Cell):
    def __init__(self, lib: ArticulusJax, inputs, info):
        aj = lib.aj
        m = lib.model
        threads = lib.threads
        control_scale = jnp.asarray(spec.BPTT_CONTROL_SCALE * info.inertia, dtype=lib.dtype)

        def solve(q0, v0, target):
            def loss(u_seq):
                # u_seq has shape (BPTT_STEPS, B, nv) for contiguous scan slices
                tau_seq = control_scale * u_seq

                def body(carry, tau_k):
                    q_c, v_c = carry
                    qn, vn = aj.step(m, q_c, v_c, tau_k, spec.DT, threads=threads)
                    return (qn, vn), qn

                _, qs = jax.lax.scan(body, (q0, v0), tau_seq)
                per_robot = (
                    jnp.sum((qs - target) ** 2, axis=(0, 2)) / spec.BPTT_STEPS
                    + spec.BPTT_EFFORT_WEIGHT * jnp.sum(u_seq * u_seq, axis=(0, 2))
                )
                return jnp.sum(per_robot), per_robot

            def iteration(u_seq, _):
                (_, per_robot), grad = jax.value_and_grad(loss, has_aux=True)(u_seq)
                return u_seq - spec.BPTT_LEARNING_RATE * grad, per_robot

            u0 = jnp.zeros((spec.BPTT_STEPS, q0.shape[0], target.shape[1]), dtype=q0.dtype)
            u_final, losses_t = jax.lax.scan(iteration, u0, None, length=spec.BPTT_ITERATIONS)
            # Transpose both to batch-first: (B, BPTT_ITERATIONS) and (B, BPTT_STEPS, nv)
            return jnp.swapaxes(losses_t, 0, 1), jnp.swapaxes(u_final, 0, 1)

        super().__init__(lib, solve, (inputs.q, inputs.v, inputs.q_target), n_outputs=2)

    def outputs(self, result):
        losses, u = result
        return {"loss": self.lib.host(losses).sum(axis=0), "u": self.lib.host(u)}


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
    def __init__(self, lib: ArticulusJax, inputs, info):
        aj = lib.aj
        m = lib.model
        frame_ids = lib.frame_ids
        lwa = lib.lwa
        threads = lib.threads
        rows = 6 * len(frame_ids)
        damping = jnp.asarray(spec.IK_DAMPING * np.eye(rows, dtype=lib.dtype))

        def solve_ik(q0, target_p, target_r):
            def iteration(q_c, _):
                rotation, position = aj.frame_placement(m, q_c, frame_ids, threads=threads)
                jacobian = aj.frame_jacobian(m, q_c, frame_ids, reference=lwa, threads=threads)
                e_lin = target_p - position
                e_ang = 0.5 * jnp.sum(jnp.cross(rotation, target_r, axis=-2), axis=-1)
                # Articulus frame_jacobian rows are [angular; linear]
                error = jnp.concatenate([e_ang, e_lin], axis=-1).reshape(target_p.shape[0], rows)
                jac = jacobian.reshape(target_p.shape[0], rows, m.nv)
                dq = _dls_step(jac, error, damping)
                return aj.integrate(m, q_c, dq, 1.0, threads=threads), None

            qf, _ = jax.lax.scan(iteration, q0, None, length=spec.IK_ITERATIONS)
            return qf

        def solve_and_grad(q_raw, target_p, target_r, goal):
            q0 = lib.wrap_q(q_raw)

            def loss(tp, theta):
                rotations = _rotation_exp(theta) @ target_r
                qf = solve_ik(q0, tp, rotations)
                return jnp.sum((lib.joints(qf) - goal) ** 2), lib.unwrap_q(qf)

            (_, qf_val), (grad_p, grad_theta) = jax.value_and_grad(
                loss, argnums=(0, 1), has_aux=True
            )(target_p, jnp.zeros_like(target_p))
            return qf_val, grad_p, grad_theta

        super().__init__(
            lib,
            solve_and_grad,
            (inputs.q, inputs.target_p, inputs.target_r, inputs.q_goal[:, info.jq:]),
            n_outputs=3,
        )

    def outputs(self, result):
        q, grad_p, grad_theta = result
        return {
            "q": self.lib.host(q),
            "grad_p": self.lib.host(grad_p),
            "grad_theta": self.lib.host(grad_theta),
        }


PROBLEMS = {
    "sim": Simulation,
    "sim_dr": Simulation,
    "sim_contacts": ContactSimulation,
    "bptt": Bptt,
    "ik": InverseKinematics,
}


def make(problem, model_name, robots, precision, device, threads, inputs, info):
    import articulus

    lib = ArticulusJax(articulus, problem, model_name, robots, precision, device, threads=threads)
    if problem in ("trajopt_fd", "trajopt_id"):
        return Trajopt(lib, problem, inputs)
    return PROBLEMS[problem](lib, inputs, info)
