"""frax (https://github.com/StanfordASL/frax), JAX on the CPU or the GPU.

Every row is one ``jax.jit(jax.vmap(...))`` of a frax function, compiled during the warmup: the
values natively (forward dynamics is frax's CRBA and Cholesky solve), the derivatives and
products through JAX's autodiff (``jacrev``, ``jvp``, ``vjp``), M x and M^-1 x as frax's matrix
times x (M^-1 is frax's CRBA and its Cholesky inverse). With several CPU threads, the batch is split over that many JAX host devices
(``--frax-cpu-mode shard``, padded to a multiple of the thread count) or one device runs XLA's
intra-op threads (``intra``).

frax's floating base differs from Articulus's: q = [p, quaternion wxyz, joints], v and tau =
[linear; angular] with the world velocity of the base origin, and the classical linear base
acceleration (linear + angular x linear). The checked outputs are converted back; they are exact
at the nominal pose's identity base orientation.
"""

from __future__ import annotations

import numpy as np

from . import Operation, swap_base, swap_base_matrix
from common import URDFS

GRAVITY = (0.0, 0.0, 9.81, 0.0, 0.0, 0.0)   # frax's spatial base acceleration from gravity
ROWS = ("RNEA", "ABA", "CRBA", "Minv", "RNEA-deriv", "ABA-deriv", "RNEA-jvp", "ABA-jvp",
        "M-matvec", "Minv-matvec", "RNEA-vjp", "ABA-vjp", "M-matvec-vjp", "Minv-matvec-vjp")


class Adapter:
    def __init__(self, args):
        import jax

        jax.config.update("jax_enable_x64", args.precision == "double")
        import frax

        self.jax, self.frax, self.args = jax, frax, args
        self.dtype = np.float64 if args.precision == "double" else np.float32
        kind = "gpu" if args.device == "cuda" else "cpu"
        self.devices = jax.devices(kind)
        self.shards = args.threads if (args.device == "cpu" and args.threads > 1
                                       and args.frax_cpu_mode == "shard") else 1
        if len(self.devices) < self.shards:
            raise SystemExit(f"JAX has {len(self.devices)} {kind} devices, expected {self.shards}")

    def supports(self, variant: str) -> bool:
        return not variant.endswith("-mimic")

    def release_model(self) -> None:
        """Evict compiled XLA executables from the finished model before loading the next one."""
        self.jax.clear_caches()

    def load(self, variant, urdf, floating, model, max_robots):
        # frax orders the joints breadth-first by default: give it Articulus's order.
        first = 2 if floating else 1
        joints = [model.joint_name(body) for body in range(first, model.num_bodies)]
        robot = self.frax.Robot(str(URDFS[urdf]), joint_ordering=joints,
                                floating_base="quaternion" if floating else None)
        if robot.nq != model.nq or robot.nv != model.nv:
            raise RuntimeError(f"{variant}: frax dimensions ({robot.nq}, {robot.nv}) differ from "
                               f"Articulus ({model.nq}, {model.nv})")
        return Loaded(self, robot, floating)


class Loaded:
    def __init__(self, adapter: Adapter, robot, floating: bool):
        self.adapter, self.robot, self.floating = adapter, robot, floating
        jax = adapter.jax
        jnp = jax.numpy

        def gravity():
            return jnp.array(GRAVITY)   # built at trace time, in the run's precision

        def rnea(q, v, a):
            return robot.rnea(q, v, a, gravity(), None)

        def aba(q, v, tau):
            return robot.forward_dynamics(q, v, tau, None)

        def mvp(q, x):
            return robot.crba(q) @ x

        def minv(q):   # frax inverts a given mass matrix (Cholesky)
            return robot.mass_matrix_inverse(robot.crba(q))

        def minvvp(q, x):
            factor = jax.scipy.linalg.cho_factor(robot.crba(q))
            return jax.scipy.linalg.cho_solve(factor, x)

        def vjp(f):
            def product(*inputs):
                *primals, bar = inputs
                out, pullback = jax.vjp(f, *primals)
                return (out, *pullback(bar))
            return product

        # Per robot; every function's inputs are (q, v, a or tau, tangent or cotangent...).
        self.functions = {
            "RNEA": (rnea, "qva"),
            "ABA": (aba, "qvt"),
            "CRBA": (robot.crba, "q"),
            "Minv": (minv, "q"),
            # Reverse mode: faster than jacfwd for both (G1, 1024 robots: 1.2-2.3x on CPU and GPU).
            "RNEA-deriv": (jax.jacrev(rnea, argnums=(0, 1)), "qva"),
            "ABA-deriv": (jax.jacrev(aba, argnums=(0, 1, 2)), "qvt"),
            "RNEA-jvp": (lambda q, v, a, dq, d: jax.jvp(rnea, (q, v, a), (dq, d, d)), "qvaQd"),
            "ABA-jvp": (lambda q, v, t, dq, d: jax.jvp(aba, (q, v, t), (dq, d, d)), "qvtQd"),
            "M-matvec": (mvp, "qd"),
            "Minv-matvec": (minvvp, "qd"),
            "RNEA-vjp": (vjp(rnea), "qvad"),
            "ABA-vjp": (vjp(aba), "qvtd"),
            "M-matvec-vjp": (vjp(mvp), "qdd"),
            "Minv-matvec-vjp": (vjp(minvvp), "qdd"),
        }
        self.compiled = {row: jax.jit(jax.vmap(f)) for row, (f, _) in self.functions.items()}

    # ---- inputs ----

    def frax_inputs(self, states):
        """frax's layout of every input letter: q, v, a, t(au), d(irection), Q (q tangent)."""
        q, v, a, tau, d = states.q, states.v, states.a, states.tau, states.direction
        dq = np.resize(d[0], q.shape[1])[None, :].repeat(q.shape[0], axis=0)
        if self.floating:
            q = np.concatenate([q[:, 4:7], q[:, 0:4], q[:, 7:]], axis=1)
            linear = a[:, 3:6] + np.cross(v[:, 0:3], v[:, 3:6])
            a = np.concatenate([linear, a[:, 0:3], a[:, 6:]], axis=1)
            v, tau = swap_base(v), swap_base(tau)
        cast = lambda x: np.ascontiguousarray(x, dtype=self.adapter.dtype)
        return {"q": cast(q), "v": cast(v), "a": cast(a), "t": cast(tau),
                "d": cast(d), "Q": cast(dq)}

    def place(self, x, robots: int):
        """Host array -> the device(s), padded and sharded over the CPU devices if any."""
        jax = self.adapter.jax
        if not (isinstance(x, np.ndarray) and x.dtype == self.adapter.dtype
                and x.flags.c_contiguous):
            x = np.ascontiguousarray(x, dtype=self.adapter.dtype)
        shards = self.adapter.shards
        if shards == 1:
            return jax.device_put(x, self.adapter.devices[0])
        padded = -(-robots // shards) * shards
        if padded != robots:
            x = np.concatenate([x, np.repeat(x[-1:], padded - robots, axis=0)])
        mesh = jax.sharding.Mesh(np.array(self.adapter.devices[:shards]), ("batch",))
        spec = jax.sharding.PartitionSpec("batch", *([None] * (x.ndim - 1)))
        return jax.device_put(x, jax.sharding.NamedSharding(mesh, spec))

    # ---- rows ----

    def operations(self, states):
        jax = self.adapter.jax
        robots = states.q.shape[0]
        host = self.frax_inputs(states)
        device = {key: self.place(value, robots) for key, value in host.items()}
        cpu = self.adapter.args.device == "cpu"
        operations = {}
        for row in ROWS:
            function = self.compiled[row]
            letters = self.functions[row][1]
            inputs = [device[letter] for letter in letters]
            host_inputs = [host[letter] for letter in letters]
            last = [None]

            def compute(function=function, inputs=inputs, last=last):
                last[0] = function(*inputs)

            def sync(last=last):
                jax.block_until_ready(last[0])

            is_jvp = row.endswith("-jvp")
            is_vjp = row.endswith("-vjp")

            def end_to_end(function=function, host_inputs=host_inputs, last=last,
                           is_jvp=is_jvp, is_vjp=is_vjp):
                placed = [self.place(x, robots) for x in host_inputs]
                out = function(*placed)
                # Match Articulus end-to-end: JVP downloads only the tangent, VJP only cotangents.
                if is_jvp:
                    out = out[1]
                elif is_vjp:
                    out = out[1:]
                last[0] = jax.tree_util.tree_map(np.asarray, out)

            operations[row] = Operation(
                compute, sync, None if cpu else end_to_end,
                lambda row=row, function=function, inputs=inputs: self.checked(
                    row, function(*inputs), states))
        return operations

    def checked(self, row: str, output, states) -> np.ndarray:
        """The output Articulus's reference returns for `row`, in Articulus's layout."""
        take = {"RNEA-deriv": 0, "ABA-deriv": 0, "RNEA-jvp": 1, "ABA-jvp": 1, "RNEA-vjp": 1,
                "ABA-vjp": 1, "M-matvec-vjp": 1, "Minv-matvec-vjp": 1}
        if row in take:
            output = output[take[row]]
        result = np.asarray(output, dtype=np.float64)[:states.q.shape[0]]
        if not self.floating:
            return result
        if row == "RNEA":
            return swap_base(result)
        if row == "ABA":   # frax's classical base acceleration -> Articulus's spatial one
            v = states.v
            linear = result[:, 0:3] - np.cross(v[:, 0:3], v[:, 3:6])
            return np.concatenate([result[:, 3:6], linear, result[:, 6:]], axis=1)
        return swap_base_matrix(result)
