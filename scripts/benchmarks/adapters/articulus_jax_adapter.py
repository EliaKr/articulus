"""Articulus JAX FFI (`articulus.jax`), CPU (SIMD + thread pool) or CUDA (XLA FFI + CUDA graphs).

Every row compiles the batched `articulus.jax` operation under `jax.jit` (with `jax.jvp`,
`jax.vjp`, and multi-tangent `jax.vmap(jax.jacfwd(...))` for derivatives). On CPU, Articulus's
native C++ thread pool handles multi-threading via `threads=args.threads`. On CUDA, XLA FFI
executes directly on the XLA stream with CUDA graph / command-buffer capture enabled.
"""

from __future__ import annotations

import numpy as np

from . import Operation
from common import import_articulus, load_model

ROWS = (
    "RNEA", "ABA", "CRBA", "Minv",
    "RNEA-deriv", "ABA-deriv",
    "RNEA-jvp", "ABA-jvp",
    "M-matvec", "Minv-matvec",
    "RNEA-vjp", "ABA-vjp", "M-matvec-vjp", "Minv-matvec-vjp",
    "AG", "CMM",
)


class Adapter:
    def __init__(self, args):
        import jax

        jax.config.update("jax_enable_x64", args.precision == "double")
        self.args = args
        self.jax = jax
        self.articulus = import_articulus()
        import articulus.jax as aj

        self.aj = aj
        self.dtype = np.float64 if args.precision == "double" else np.float32
        kind = "gpu" if args.device == "cuda" else "cpu"
        self.device = jax.devices(kind)[0]

    def supports(self, variant: str) -> bool:
        return True

    def release_model(self) -> None:
        self.aj.clear_traced_objects_cache()
        self.jax.clear_caches()

    def load(self, variant, urdf, floating, model, max_robots):
        typed_model = load_model(self.articulus, urdf, self.args.precision, floating_base=floating)
        return Loaded(self, typed_model, floating)


class Loaded:
    def __init__(self, adapter: Adapter, model, floating: bool):
        self.adapter = adapter
        self.model = model
        self.floating = floating

    def _put(self, x: np.ndarray):
        arr = np.ascontiguousarray(x, dtype=self.adapter.dtype)
        return self.adapter.jax.device_put(arr, self.adapter.device)

    def operations(self, states):
        jax = self.adapter.jax
        jnp = jax.numpy
        aj = self.adapter.aj
        m = self.model
        dtype = self.adapter.dtype
        cpu = self.adapter.args.device == "cpu"
        threads = self.adapter.args.threads if cpu else 1
        robots, nv = states.v.shape
        floating = self.floating

        q_h = np.ascontiguousarray(states.q, dtype=dtype)
        v_h = np.ascontiguousarray(states.v, dtype=dtype)
        a_h = np.ascontiguousarray(states.a, dtype=dtype)
        tau_h = np.ascontiguousarray(states.tau, dtype=dtype)
        d_h = np.ascontiguousarray(states.direction, dtype=dtype)

        q_d = self._put(q_h)
        v_d = self._put(v_h)
        a_d = self._put(a_h)
        tau_d = self._put(tau_h)
        d_d = self._put(d_h)
        d2_d = self._put(d_h)

        def cfg_val(q_arr):
            if not floating:
                return q_arr
            return aj.Configuration.from_q(m, q_arr)

        def cfg_tan(q_arr, dq_arr):
            """Differentiable configuration perturbed from q_arr by tangent dq_arr."""
            if not floating:
                return q_arr + dq_arr
            base = aj.SE3.from_value(q_arr[..., :7]).integrate(dq_arr[..., :6])
            return aj.Configuration.from_blocks(m, base, q_arr[..., 7:] + dq_arr[..., 6:])

        # Primal functions
        fn_rnea = jax.jit(lambda q, v, a: aj.rnea(m, cfg_val(q), v, a, threads=threads))
        fn_aba = jax.jit(lambda q, v, t: aj.aba(m, cfg_val(q), v, t, threads=threads))
        fn_crba = jax.jit(lambda q: aj.crba(m, cfg_val(q), threads=threads))

        eye_nv = jnp.eye(nv, dtype=dtype)

        def _minv(q):
            def col(e):
                e_b = jnp.broadcast_to(e, (q.shape[0], nv))
                return aj.inverse_mass_matvec(m, cfg_val(q), e_b, threads=threads)

            return jax.vmap(col, out_axes=-1)(eye_nv)

        fn_minv = jax.jit(_minv)
        fn_mvp = jax.jit(lambda q, x: aj.mass_matvec(m, cfg_val(q), x, threads=threads))
        fn_minvvp = jax.jit(lambda q, x: aj.inverse_mass_matvec(m, cfg_val(q), x, threads=threads))
        fn_ag = jax.jit(lambda q: aj.centroidal_map(m, cfg_val(q), threads=threads))
        fn_cmm = jax.jit(lambda q, v: aj.centroidal_momentum(m, cfg_val(q), v, threads=threads))

        # Derivatives: multi-tangent jacfwd (maps directly to TangentGroup FFI kernels)
        def _rnea_deriv_one(q1, v1, a1):
            z = jnp.zeros_like(v1)
            f = lambda dq, dv: aj.rnea(m, cfg_tan(q1, dq), dv, a1, threads=threads)
            dtau_dq, dtau_dv = jax.jacfwd(f, argnums=(0, 1))(z, v1)
            M = aj.crba(m, cfg_val(q1), threads=threads)
            return dtau_dq, dtau_dv, M

        def _aba_deriv_one(q1, v1, t1):
            z = jnp.zeros_like(v1)
            f = lambda dq, dv, dt: aj.aba(m, cfg_tan(q1, dq), dv, dt, threads=threads)
            return jax.jacfwd(f, argnums=(0, 1, 2))(z, v1, t1)

        fn_rnea_deriv = jax.jit(jax.vmap(_rnea_deriv_one))
        fn_aba_deriv = jax.jit(jax.vmap(_aba_deriv_one))

        # JVP
        def _rnea_jvp(q, v, a, d):
            z = jnp.zeros_like(v)
            return jax.jvp(
                lambda dq, dv, da: aj.rnea(m, cfg_tan(q, dq), dv, da, threads=threads),
                (z, v, a), (d, d, d),
            )

        def _aba_jvp(q, v, t, d):
            z = jnp.zeros_like(v)
            return jax.jvp(
                lambda dq, dv, dt: aj.aba(m, cfg_tan(q, dq), dv, dt, threads=threads),
                (z, v, t), (d, d, d),
            )

        fn_rnea_jvp = jax.jit(_rnea_jvp)
        fn_aba_jvp = jax.jit(_aba_jvp)

        # VJP
        def _rnea_vjp(q, v, a, bar):
            z = jnp.zeros_like(v)
            out, pb = jax.vjp(
                lambda dq, dv, da: aj.rnea(m, cfg_tan(q, dq), dv, da, threads=threads),
                z, v, a,
            )
            return (out, *pb(bar))

        def _aba_vjp(q, v, t, bar):
            z = jnp.zeros_like(v)
            out, pb = jax.vjp(
                lambda dq, dv, dt: aj.aba(m, cfg_tan(q, dq), dv, dt, threads=threads),
                z, v, t,
            )
            return (out, *pb(bar))

        def _mvp_vjp(q, x, bar):
            z = jnp.zeros_like(x)
            out, pb = jax.vjp(
                lambda dq, dx: aj.mass_matvec(m, cfg_tan(q, dq), dx, threads=threads),
                z, x,
            )
            return (out, *pb(bar))

        def _minvvp_vjp(q, x, bar):
            z = jnp.zeros_like(x)
            out, pb = jax.vjp(
                lambda dq, dx: aj.inverse_mass_matvec(m, cfg_tan(q, dq), dx, threads=threads),
                z, x,
            )
            return (out, *pb(bar))

        fn_rnea_vjp = jax.jit(_rnea_vjp)
        fn_aba_vjp = jax.jit(_aba_vjp)
        fn_mvp_vjp = jax.jit(_mvp_vjp)
        fn_minvvp_vjp = jax.jit(_minvvp_vjp)

        specs = {
            "RNEA": (fn_rnea, (q_d, v_d, a_d), (q_h, v_h, a_h), None, None),
            "ABA": (fn_aba, (q_d, v_d, tau_d), (q_h, v_h, tau_h), None, None),
            "CRBA": (fn_crba, (q_d,), (q_h,), None, None),
            "Minv": (fn_minv, (q_d,), (q_h,), None, None),
            "RNEA-deriv": (fn_rnea_deriv, (q_d, v_d, a_d), (q_h, v_h, a_h), None, 0),
            "ABA-deriv": (fn_aba_deriv, (q_d, v_d, tau_d), (q_h, v_h, tau_h), None, 0),
            "RNEA-jvp": (fn_rnea_jvp, (q_d, v_d, a_d, d_d), (q_h, v_h, a_h, d_h), 1, 1),
            "ABA-jvp": (fn_aba_jvp, (q_d, v_d, tau_d, d_d), (q_h, v_h, tau_h, d_h), 1, 1),
            "M-matvec": (fn_mvp, (q_d, d_d), (q_h, d_h), None, None),
            "Minv-matvec": (fn_minvvp, (q_d, d_d), (q_h, d_h), None, None),
            "RNEA-vjp": (fn_rnea_vjp, (q_d, v_d, a_d, d_d), (q_h, v_h, a_h, d_h), slice(1, None), 1),
            "ABA-vjp": (fn_aba_vjp, (q_d, v_d, tau_d, d_d), (q_h, v_h, tau_h, d_h), slice(1, None), 1),
            "M-matvec-vjp": (fn_mvp_vjp, (q_d, d_d, d2_d), (q_h, d_h, d_h), slice(1, None), 1),
            "Minv-matvec-vjp": (fn_minvvp_vjp, (q_d, d_d, d2_d), (q_h, d_h, d_h), slice(1, None), 1),
            "AG": (fn_ag, (q_d,), (q_h,), None, None),
            "CMM": (fn_cmm, (q_d, v_d), (q_h, v_h), None, None),
        }

        ops = {}
        for row, (fn, dev_in, host_in, e2e_take, check_take) in specs.items():
            last = [None]

            def compute(fn=fn, dev_in=dev_in, last=last):
                last[0] = fn(*dev_in)

            def sync(last=last):
                jax.block_until_ready(last[0])

            def end_to_end(fn=fn, host_in=host_in, e2e_take=e2e_take, last=last):
                placed = [self._put(x) for x in host_in]
                out = fn(*placed)
                if e2e_take is not None:
                    out = out[e2e_take]
                last[0] = jax.tree_util.tree_map(np.asarray, out)

            def result(fn=fn, dev_in=dev_in, check_take=check_take):
                out = fn(*dev_in)
                if check_take is not None:
                    out = out[check_take]
                return np.asarray(out, dtype=np.float64)

            ops[row] = Operation(compute, sync, None if cpu else end_to_end, result)
        return ops
