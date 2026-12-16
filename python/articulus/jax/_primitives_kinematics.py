"""JAX Primitive definitions for Phase 2: kinematics, Jacobians, COM, configuration,
centroidal dynamics, and multi-tangent jacfwd (TangentGroup) batching."""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np

from ._ffi import ModelRef, _require_jax, ffi_lower

# Frame kinematics
frame_kinematics_p: Any = None
frame_kinematics_jvp_p: Any = None
frame_kinematics_vjp_p: Any = None

# Frame & body Jacobians
frame_jacobian_p: Any = None
frame_jacobian_jvp_p: Any = None
frame_jacobian_vjp_p: Any = None

body_jacobian_p: Any = None
body_jacobian_jvp_p: Any = None
body_jacobian_vjp_p: Any = None

# Center of mass & COM Jacobian
center_of_mass_p: Any = None
center_of_mass_jvp_p: Any = None
center_of_mass_vjp_p: Any = None

center_of_mass_jacobian_p: Any = None
center_of_mass_jacobian_jvp_p: Any = None
center_of_mass_jacobian_vjp_p: Any = None

# Configuration ops
integrate_p: Any = None
integrate_jvp_p: Any = None
integrate_vjp_p: Any = None

difference_p: Any = None
difference_jvp_p: Any = None
difference_vjp_p: Any = None

# Centroidal dynamics
centroidal_momentum_p: Any = None
centroidal_momentum_jvp_p: Any = None
centroidal_momentum_vjp_p: Any = None

centroidal_momentum_time_variation_p: Any = None
centroidal_momentum_time_variation_jvp_p: Any = None
centroidal_momentum_time_variation_vjp_p: Any = None

centroidal_map_p: Any = None
centroidal_map_jvp_p: Any = None
centroidal_map_vjp_p: Any = None

centroidal_map_state_p: Any = None
centroidal_map_state_jvp_p: Any = None

centroidal_map_matvec_p: Any = None
centroidal_map_matvec_jvp_p: Any = None
centroidal_map_matvec_vjp_p: Any = None

centroidal_map_transpose_matvec_p: Any = None
centroidal_map_transpose_matvec_jvp_p: Any = None
centroidal_map_transpose_matvec_vjp_p: Any = None

centroidal_map_time_variation_p: Any = None
centroidal_map_time_variation_jvp_p: Any = None
centroidal_map_time_variation_vjp_p: Any = None

centroidal_map_time_variation_matvec_p: Any = None
centroidal_map_time_variation_matvec_jvp_p: Any = None
centroidal_map_time_variation_matvec_vjp_p: Any = None

centroidal_map_time_variation_transpose_matvec_p: Any = None
centroidal_map_time_variation_transpose_matvec_jvp_p: Any = None
centroidal_map_time_variation_transpose_matvec_vjp_p: Any = None

# Multi-tangent dynamics JVP group primitives
rnea_jvp_group_p: Any = None
aba_jvp_group_p: Any = None
step_jvp_group_p: Any = None


def register_kinematics_primitives(
    *,
    rnea_jvp_p: Any,
    aba_jvp_p: Any,
    step_jvp_p: Any,
    make_step_carrier_fn: Any,
) -> None:
    """Register all Phase 2 primitives and multi-tangent jacfwd batchers."""
    global frame_kinematics_p, frame_kinematics_jvp_p, frame_kinematics_vjp_p
    global frame_jacobian_p, frame_jacobian_jvp_p, frame_jacobian_vjp_p
    global body_jacobian_p, body_jacobian_jvp_p, body_jacobian_vjp_p
    global center_of_mass_p, center_of_mass_jvp_p, center_of_mass_vjp_p
    global center_of_mass_jacobian_p, center_of_mass_jacobian_jvp_p, center_of_mass_jacobian_vjp_p
    global integrate_p, integrate_jvp_p, integrate_vjp_p
    global difference_p, difference_jvp_p, difference_vjp_p
    global centroidal_momentum_p, centroidal_momentum_jvp_p, centroidal_momentum_vjp_p
    global centroidal_momentum_time_variation_p, centroidal_momentum_time_variation_jvp_p
    global centroidal_momentum_time_variation_vjp_p
    global centroidal_map_p, centroidal_map_jvp_p, centroidal_map_vjp_p
    global centroidal_map_state_p, centroidal_map_state_jvp_p
    global centroidal_map_matvec_p, centroidal_map_matvec_jvp_p, centroidal_map_matvec_vjp_p
    global centroidal_map_transpose_matvec_p, centroidal_map_transpose_matvec_jvp_p
    global centroidal_map_transpose_matvec_vjp_p
    global centroidal_map_time_variation_p, centroidal_map_time_variation_jvp_p
    global centroidal_map_time_variation_vjp_p
    global centroidal_map_time_variation_matvec_p, centroidal_map_time_variation_matvec_jvp_p
    global centroidal_map_time_variation_matvec_vjp_p
    global centroidal_map_time_variation_transpose_matvec_p
    global centroidal_map_time_variation_transpose_matvec_jvp_p
    global centroidal_map_time_variation_transpose_matvec_vjp_p
    global rnea_jvp_group_p, aba_jvp_group_p, step_jvp_group_p

    _require_jax()
    import jax.core as jax_core
    import jax.numpy as jnp
    from jax.extend import core as jcore
    from jax.interpreters import ad, batching, mlir, partial_eval as pe, xla

    ShapedArray = jax_core.ShapedArray

    def _is_zero(x) -> bool:
        return type(x) is ad.Zero

    def _zero_like(val):
        return ad.Zero(ShapedArray(val.shape, val.dtype))

    def _mat_t(t, primal):
        return jnp.zeros(primal.shape, dtype=primal.dtype) if _is_zero(t) else t

    def _mat_ct(ct, aval):
        return jnp.zeros(aval.shape, dtype=aval.dtype) if _is_zero(ct) else ct

    def _empty(dtype):
        return jnp.zeros((0,), dtype=dtype)

    def _make_batcher(prim, opt_indices: tuple[int, ...] = ()):
        """Generic vmap batcher handling both optional `(0,)` inputs and `(0,)` outputs."""
        opt_set = frozenset(opt_indices)

        def _batcher(vals, bdims, **params):
            vmap_size = None
            b_inner = None
            for idx, (x, bd) in enumerate(zip(vals, bdims)):
                if bd is not None:
                    vmap_size = x.shape[bd]
                    if idx not in opt_set or x.shape != (0,):
                        x_moved = jnp.moveaxis(x, bd, 0)
                        b_inner = x_moved.shape[1]
                        break
            if b_inner is None:
                for idx, (x, bd) in enumerate(zip(vals, bdims)):
                    if idx not in opt_set or x.shape != (0,):
                        b_inner = x.shape[0]
                        break
            assert vmap_size is not None and b_inner is not None

            flat_args = []
            for idx, (x, bd) in enumerate(zip(vals, bdims)):
                if bd is None:
                    if idx in opt_set and x.shape == (0,):
                        flat_args.append(x)
                    else:
                        trailing = x.shape[1:]
                        flat_args.append(
                            jnp.broadcast_to(x[None, ...], (vmap_size, b_inner, *trailing)).reshape(
                                vmap_size * b_inner, *trailing
                            )
                        )
                else:
                    x_moved = jnp.moveaxis(x, bd, 0)
                    trailing = x_moved.shape[2:]
                    flat_args.append(x_moved.reshape(vmap_size * b_inner, *trailing))

            res = prim.bind(*flat_args, **params)
            if prim.multiple_results:
                outs = []
                out_bdims = []
                for r in res:
                    if r.shape == (0,):
                        outs.append(r)
                        out_bdims.append(None)
                    else:
                        outs.append(r.reshape(vmap_size, b_inner, *r.shape[1:]))
                        out_bdims.append(0)
                return tuple(outs), tuple(out_bdims)
            if res.shape == (0,):
                return res, None
            return res.reshape(vmap_size, b_inner, *res.shape[1:]), 0

        return _batcher

    def _make_jvp_group_batcher(
        jvp_prim,
        group_prim,
        num_primals: int,
        *,
        opt_indices: tuple[int, ...] = (),
        self_grouped: bool = False,
    ):
        """Batcher that detects the `jacfwd` pattern (unbatched primals + batched tangents)
        and dispatches directly to Articulus's multi-tangent `TangentGroup<T>` kernels!
        Also supports outer `vmap` over an already-grouped primitive (`vmap(jacfwd(f))`)."""
        opt_set = frozenset(opt_indices)
        fallback = _make_batcher(jvp_prim, opt_indices=opt_indices)

        def _batcher(vals, bdims, **params):
            cur_group = params.get("group_count", 1) if self_grouped else 1
            prim_bdims = bdims[:num_primals]
            tang_bdims = bdims[num_primals:]

            # Case 1: Already grouped (group_count=K > 1) and being outer-vmapped over V robots.
            if self_grouped and cur_group > 1:
                vmap_size = None
                for x, bd in zip(vals, bdims):
                    if bd is not None:
                        vmap_size = x.shape[bd]
                        break
                assert vmap_size is not None
                b_primal = (
                    jnp.moveaxis(vals[0], bdims[0], 0).shape[1]
                    if bdims[0] is not None
                    else vals[0].shape[0]
                )
                flat_args = []
                for idx, (x, bd) in enumerate(zip(vals, bdims)):
                    is_primal = idx < num_primals
                    expected_inner = b_primal if is_primal else b_primal * cur_group
                    if bd is None:
                        if idx in opt_set and x.shape == (0,):
                            flat_args.append(x)
                        else:
                            trailing = x.shape[1:]
                            flat_args.append(
                                jnp.broadcast_to(
                                    x[None, ...], (vmap_size, expected_inner, *trailing)
                                ).reshape(vmap_size * expected_inner, *trailing)
                            )
                    else:
                        x_moved = jnp.moveaxis(x, bd, 0)
                        trailing = x_moved.shape[2:]
                        flat_args.append(x_moved.reshape(vmap_size * expected_inner, *trailing))
                res = jvp_prim.bind(*flat_args, **params)
                if jvp_prim.multiple_results:
                    outs, out_bdims = [], []
                    for r in res:
                        if r.shape == (0,):
                            outs.append(r)
                            out_bdims.append(None)
                        else:
                            outs.append(r.reshape(vmap_size, b_primal * cur_group, *r.shape[1:]))
                            out_bdims.append(0)
                    return tuple(outs), tuple(out_bdims)
                return res.reshape(vmap_size, b_primal * cur_group, *res.shape[1:]), 0

            # Case 2: jacfwd pattern — all primals unbatched, >= 1 tangent batched with K > 1.
            if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
                k_size = None
                for x, bd in zip(vals[num_primals:], tang_bdims):
                    if bd is not None:
                        k_size = x.shape[bd]
                        break
                b_primal = vals[0].shape[0]
                if k_size is not None and k_size > 1 and b_primal > 0:
                    flat_args = list(vals[:num_primals])
                    for offset, (x, bd) in enumerate(zip(vals[num_primals:], tang_bdims)):
                        idx = num_primals + offset
                        if bd is None:
                            if idx in opt_set and x.shape == (0,):
                                flat_args.append(x)
                            else:
                                trailing = x.shape[1:]
                                flat_args.append(
                                    jnp.broadcast_to(
                                        x[:, None, ...], (b_primal, k_size, *trailing)
                                    ).reshape(b_primal * k_size, *trailing)
                                )
                        else:
                            # (K, B, *trailing) -> (B, K, *trailing) -> (B*K, *trailing)
                            x_kb = jnp.moveaxis(x, bd, 0)
                            trailing = x_kb.shape[2:]
                            flat_args.append(
                                jnp.moveaxis(x_kb, 0, 1).reshape(b_primal * k_size, *trailing)
                            )
                    gparams = dict(params)
                    gparams["group_count"] = k_size
                    res = group_prim.bind(*flat_args, **gparams)
                    if group_prim.multiple_results:
                        outs, out_bdims = [], []
                        for r in res:
                            if r.shape == (0,):
                                outs.append(r)
                                out_bdims.append(None)
                            else:
                                # (B*K, *ot) -> (B, K, *ot) -> (K, B, *ot)
                                r_bk = r.reshape(b_primal, k_size, *r.shape[1:])
                                outs.append(jnp.moveaxis(r_bk, 1, 0))
                                out_bdims.append(0)
                        return tuple(outs), tuple(out_bdims)
                    r_bk = res.reshape(b_primal, k_size, *res.shape[1:])
                    return jnp.moveaxis(r_bk, 1, 0), 0

            return fallback(vals, bdims, **params)

        return _batcher

    def _can_fuse_kin(tangents) -> bool:
        for t in tangents:
            if _is_zero(t):
                continue
            cur = t
            while cur is not None:
                if isinstance(cur, pe.JaxprTracer):
                    return False
                cur = getattr(cur, "val", None)
        return True

    def _register_kin_val_jvp_rules(
        val_jvp_prim,
        keep_prim,
        jvp_prim,
        *,
        n_primals: int,
        n_primal_outs: int,
        kept_aval_fn=None,
        opt_indices: tuple[int, ...] = (),
        jvp_extra_params: dict[str, Any] | None = None,
        primal_in_fn=None,
    ):
        """Register vmap batcher + partial_eval_jaxpr_custom rule for fused kinematics/centroidal
        `*_val_jvp` primitives."""
        import jax
        from jax._src.core import Var as _Var
        from jax._src.interpreters import partial_eval as _pe

        fallback = _make_batcher(val_jvp_prim, opt_indices=opt_indices)

        def _make_p_ins(prim_seq):
            if primal_in_fn is not None:
                return primal_in_fn(prim_seq)
            return [prim_seq[0], prim_seq[0], *prim_seq[1:]]

        def _batcher(vals, bdims, **params):
            prim_vals = vals[:n_primals]
            prim_bdims = bdims[:n_primals]
            tang_vals = vals[n_primals:]
            tang_bdims = bdims[n_primals:]
            if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
                k_res = keep_prim.bind(*_make_p_ins(prim_vals), **params)
                if kept_aval_fn is not None:
                    p_outs = k_res[:n_primal_outs]
                    kept_mid = (k_res[n_primal_outs],)
                else:
                    p_outs = k_res if keep_prim.multiple_results else (k_res,)
                    kept_mid = ()
                jvp_params = dict(params)
                if jvp_extra_params:
                    jvp_params.update(jvp_extra_params)
                t_res = jax.vmap(
                    lambda *ts: jvp_prim.bind(*prim_vals, *kept_mid, *ts, **jvp_params),
                    in_axes=tang_bdims,
                )(*tang_vals)
                if not jvp_prim.multiple_results:
                    t_res = (t_res,)
                t_bdims = tuple(None if r.shape == (0,) else 0 for r in t_res)
                return (*p_outs, *t_res), (*((None,) * n_primal_outs), *t_bdims)
            return fallback(vals, bdims, **params)

        batching.primitive_batchers[val_jvp_prim] = _batcher

        def _pe_rule(saveable, unks_in, inst_in, eqn):
            if not any(unks_in):
                n_out = len(eqn.outvars)
                return eqn, None, [False] * n_out, [False] * n_out, []
            if any(unks_in[:n_primals]):
                res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _Var)]
                n_out = len(eqn.outvars)
                return None, eqn, [True] * n_out, [True] * n_out, res
            prim_ins = list(eqn.invars[:n_primals])
            tang_ins = list(eqn.invars[n_primals:])
            primal_outs = list(eqn.outvars[:n_primal_outs])
            tangent_outs = list(eqn.outvars[n_primal_outs:])
            if kept_aval_fn is not None:
                kept_var = _Var(kept_aval_fn(prim_ins[0].aval, eqn.params))
                kept_out = [kept_var]
            else:
                kept_out = []
            eqn1 = eqn.replace(
                primitive=keep_prim,
                invars=_make_p_ins(prim_ins),
                outvars=[*primal_outs, *kept_out],
            )
            jvp_params = dict(eqn.params)
            if jvp_extra_params:
                jvp_params.update(jvp_extra_params)
            eqn2 = eqn.replace(
                primitive=jvp_prim,
                invars=[*prim_ins, *kept_out, *tang_ins],
                outvars=tangent_outs,
                params=jvp_params,
            )
            res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _Var)]
            res.extend(kept_out)
            unks_out = [False] * n_primal_outs + [True] * len(tangent_outs)
            inst_out = [False] * n_primal_outs + [True] * len(tangent_outs)
            return eqn1, eqn2, unks_out, inst_out, res

        _pe.partial_eval_jaxpr_custom_rules[val_jvp_prim] = _pe_rule

    def _register_model_ffi(
        prim,
        target_base: str,
        *,
        drop_indices: tuple[int, ...] = (),
        opt_indices: tuple[int, ...] = (),
        extra_attr_fn: Any = None,
        register_batcher: bool = True,
    ):
        drop_set = frozenset(drop_indices)

        def _make_rule(platform: str):
            def _rule(ctx, *operands, model_ref: ModelRef, threads: int, **extra):
                kept_ops = tuple(op for i, op in enumerate(operands) if i not in drop_set)
                kept_avals = (
                    None
                    if not drop_set
                    else tuple(a for i, a in enumerate(ctx.avals_in) if i not in drop_set)
                )
                attrs: dict[str, Any] = {"threads": threads}
                if extra_attr_fn is not None:
                    attrs.update(extra_attr_fn(extra))
                return ffi_lower(
                    target_base,
                    ctx,
                    kept_ops,
                    platform=platform,
                    model_ref=model_ref,
                    avals_in=kept_avals,
                    extra_attrs=attrs,
                )

            return _rule

        prim.def_impl(partial(xla.apply_primitive, prim))
        mlir.register_lowering(prim, _make_rule("cpu"), platform="cpu")
        mlir.register_lowering(prim, _make_rule("cuda"), platform="cuda")
        if register_batcher:
            batching.primitive_batchers[prim] = _make_batcher(prim, opt_indices=opt_indices)

    # ==========================================================================================
    # 1. FRAME KINEMATICS
    # ==========================================================================================

    # frame_kinematics_p: (q_val, q_car, v, a) -> (pose_12, pose_car, vel, acc)
    frame_kinematics_p = jcore.Primitive("articulus_frame_kinematics")
    frame_kinematics_p.multiple_results = True

    def _fk_ae(qv, qc, v, a, *, model_ref, threads, frames, reference, has_v, has_a):
        B = qv.shape[0]
        F = len(frames)
        dt = qv.dtype
        return (
            ShapedArray((B, F, 12), dt),
            ShapedArray((B, F, 6), dt),
            ShapedArray((B, F, 6), dt) if has_v else ShapedArray((0,), dt),
            ShapedArray((B, F, 6), dt) if has_a else ShapedArray((0,), dt),
        )

    frame_kinematics_p.def_abstract_eval(_fk_ae)
    frame_kinematics_p.def_impl(partial(xla.apply_primitive, frame_kinematics_p))

    def _make_fk_lowering(platform: str):
        def _rule(ctx, qv, qc, v, a, *, model_ref, threads, frames, reference, has_v, has_a):
            pose_12, vel, acc = ffi_lower(
                "articulus.frame_kinematics",
                ctx,
                (qv, v, a),
                platform=platform,
                model_ref=model_ref,
                avals_in=(ctx.avals_in[0], ctx.avals_in[2], ctx.avals_in[3]),
                avals_out=(ctx.avals_out[0], ctx.avals_out[2], ctx.avals_out[3]),
                extra_attrs={
                    "threads": threads,
                    "frames": np.asarray(frames, dtype=np.int32),
                    "reference": int(reference),
                },
            )
            car_aval = ctx.avals_out[1]
            car_ctx = ctx.replace(avals_in=[], avals_out=[car_aval])
            (pose_car,) = mlir.lower_fun(
                lambda: jnp.zeros(car_aval.shape, dtype=car_aval.dtype), multiple_results=False
            )(car_ctx)
            return (pose_12, pose_car, vel, acc)

        return _rule

    mlir.register_lowering(frame_kinematics_p, _make_fk_lowering("cpu"), platform="cpu")
    mlir.register_lowering(frame_kinematics_p, _make_fk_lowering("cuda"), platform="cuda")
    batching.primitive_batchers[frame_kinematics_p] = _make_batcher(
        frame_kinematics_p, opt_indices=(2, 3)
    )

    frame_kinematics_jvp_p = jcore.Primitive("articulus_frame_kinematics_jvp")
    frame_kinematics_jvp_p.multiple_results = True

    def _fk_jvp_ae(q, v, a, dq, dv, da, *, model_ref, threads, frames, reference, has_v, has_a, group_count):
        rows = dq.shape[0]
        F = len(frames)
        dt = q.dtype
        return (
            ShapedArray((rows, F, 6), dt),
            ShapedArray((rows, F, 6), dt) if has_v else ShapedArray((0,), dt),
            ShapedArray((rows, F, 6), dt) if has_a else ShapedArray((0,), dt),
        )

    frame_kinematics_jvp_p.def_abstract_eval(_fk_jvp_ae)
    _register_model_ffi(
        frame_kinematics_jvp_p,
        "articulus.frame_kinematics_jvp",
        opt_indices=(1, 2, 4, 5),
        extra_attr_fn=lambda e: {
            "frames": np.asarray(e["frames"], dtype=np.int32),
            "reference": int(e["reference"]),
            "group_count": int(e["group_count"]),
        },
        register_batcher=False,
    )
    batching.primitive_batchers[frame_kinematics_jvp_p] = _make_jvp_group_batcher(
        frame_kinematics_jvp_p,
        frame_kinematics_jvp_p,
        num_primals=3,
        opt_indices=(1, 2, 4, 5),
        self_grouped=True,
    )

    frame_kinematics_vjp_p = jcore.Primitive("articulus_frame_kinematics_vjp")
    frame_kinematics_vjp_p.multiple_results = True

    def _fk_vjp_ae(q, v, a, pb, vb, ab, *, model_ref, threads, frames, reference, has_v, has_a):
        B = q.shape[0]
        dt = q.dtype
        nv = model_ref.nv
        return (
            ShapedArray((B, nv), dt),
            ShapedArray((B, nv), dt) if has_v else ShapedArray((0,), dt),
            ShapedArray((B, nv), dt) if has_a else ShapedArray((0,), dt),
        )

    frame_kinematics_vjp_p.def_abstract_eval(_fk_vjp_ae)
    _register_model_ffi(
        frame_kinematics_vjp_p,
        "articulus.frame_kinematics_vjp",
        opt_indices=(1, 2, 3, 4, 5),
        extra_attr_fn=lambda e: {
            "frames": np.asarray(e["frames"], dtype=np.int32),
            "reference": int(e["reference"]),
        },
    )

    frame_kinematics_val_jvp_p = jcore.Primitive("articulus_frame_kinematics_val_jvp")
    frame_kinematics_val_jvp_p.multiple_results = True

    def _fk_val_jvp_ae(q, v, a, dq, dv, da, *, model_ref, threads, frames, reference, has_v, has_a):
        B = q.shape[0]
        F = len(frames)
        dt = q.dtype
        return (
            ShapedArray((B, F, 12), dt),
            ShapedArray((B, F, 6), dt),
            ShapedArray((B, F, 6), dt) if has_v else ShapedArray((0,), dt),
            ShapedArray((B, F, 6), dt) if has_a else ShapedArray((0,), dt),
            ShapedArray((B, F, 6), dt),
            ShapedArray((B, F, 6), dt) if has_v else ShapedArray((0,), dt),
            ShapedArray((B, F, 6), dt) if has_a else ShapedArray((0,), dt),
        )

    frame_kinematics_val_jvp_p.def_abstract_eval(_fk_val_jvp_ae)
    frame_kinematics_val_jvp_p.def_impl(partial(xla.apply_primitive, frame_kinematics_val_jvp_p))

    def _make_fk_val_jvp_lowering(platform: str):
        def _rule(ctx, q, v, a, dq, dv, da, *, model_ref, threads, frames, reference, has_v, has_a):
            av_out = (
                ctx.avals_out[0], ctx.avals_out[2], ctx.avals_out[3],
                ctx.avals_out[4], ctx.avals_out[5], ctx.avals_out[6],
            )
            pose_12, vel, acc, dpose, dvel, dacc = ffi_lower(
                "articulus.frame_kinematics_val_jvp",
                ctx,
                (q, v, a, dq, dv, da),
                platform=platform,
                model_ref=model_ref,
                avals_out=av_out,
                extra_attrs={
                    "threads": threads,
                    "frames": np.asarray(frames, dtype=np.int32),
                    "reference": int(reference),
                },
            )
            car_aval = ctx.avals_out[1]
            car_ctx = ctx.replace(avals_in=[], avals_out=[car_aval])
            (pose_car,) = mlir.lower_fun(
                lambda: jnp.zeros(car_aval.shape, dtype=car_aval.dtype), multiple_results=False
            )(car_ctx)
            return (pose_12, pose_car, vel, acc, dpose, dvel, dacc)

        return _rule

    mlir.register_lowering(frame_kinematics_val_jvp_p, _make_fk_val_jvp_lowering("cpu"), platform="cpu")
    mlir.register_lowering(frame_kinematics_val_jvp_p, _make_fk_val_jvp_lowering("cuda"), platform="cuda")
    _register_kin_val_jvp_rules(
        frame_kinematics_val_jvp_p,
        frame_kinematics_p,
        frame_kinematics_jvp_p,
        n_primals=3,
        n_primal_outs=4,
        opt_indices=(1, 2, 4, 5),
        jvp_extra_params={"group_count": 1},
    )

    def _fk_jvp(primals, tangents, *, model_ref, threads, frames, reference, has_v, has_a):
        qv, qc, v, a = primals
        _dqv, dqc, dv, da = tangents
        if _is_zero(dqc) and (not has_v or _is_zero(dv)) and (not has_a or _is_zero(da)):
            pose_12, pose_car, vel, acc = frame_kinematics_p.bind(
                qv, qc, v, a,
                model_ref=model_ref, threads=threads, frames=frames, reference=reference,
                has_v=has_v, has_a=has_a,
            )
            return (pose_12, pose_car, vel, acc), (
                _zero_like(pose_12),
                _zero_like(pose_car),
                _zero_like(vel),
                _zero_like(acc),
            )
        dq_in = _mat_t(dqc, qc)
        dv_in = _mat_t(dv, v) if has_v else v
        da_in = _mat_t(da, a) if has_a else a
        if _can_fuse_kin((dqc,) + ((dv,) if has_v else ()) + ((da,) if has_a else ())):
            pose_12, pose_car, vel, acc, dpose, dvel, dacc = frame_kinematics_val_jvp_p.bind(
                qv, v, a, dq_in, dv_in, da_in,
                model_ref=model_ref, threads=threads, frames=frames, reference=reference,
                has_v=has_v, has_a=has_a,
            )
            return (pose_12, pose_car, vel, acc), (
                _zero_like(pose_12),
                dpose,
                dvel if has_v else _zero_like(vel),
                dacc if has_a else _zero_like(acc),
            )
        pose_12, pose_car, vel, acc = frame_kinematics_p.bind(
            qv, qc, v, a,
            model_ref=model_ref, threads=threads, frames=frames, reference=reference,
            has_v=has_v, has_a=has_a,
        )
        dpose, dvel, dacc = frame_kinematics_jvp_p.bind(
            qv, v, a, dq_in, dv_in, da_in,
            model_ref=model_ref, threads=threads, frames=frames, reference=reference,
            has_v=has_v, has_a=has_a, group_count=1,
        )
        return (pose_12, pose_car, vel, acc), (
            _zero_like(pose_12),
            dpose,
            dvel if has_v else _zero_like(vel),
            dacc if has_a else _zero_like(acc),
        )

    def _fk_jvp_transpose(
        cts, q, v, a, dq, dv, da, *, model_ref, threads, frames, reference, has_v, has_a, group_count
    ):
        assert group_count == 1
        p_bar, v_bar_ct, a_bar_ct = cts
        if _is_zero(p_bar) and (not has_v or _is_zero(v_bar_ct)) and (not has_a or _is_zero(a_bar_ct)):
            return (
                None, None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                ad.Zero(da.aval) if ad.is_undefined_primal(da) else None,
            )
        dt = q.dtype
        pb_in = _empty(dt) if _is_zero(p_bar) else p_bar
        vb_in = _empty(dt) if (not has_v or _is_zero(v_bar_ct)) else v_bar_ct
        ab_in = _empty(dt) if (not has_a or _is_zero(a_bar_ct)) else a_bar_ct
        qb, vb, ab = frame_kinematics_vjp_p.bind(
            q, v, a, pb_in, vb_in, ab_in,
            model_ref=model_ref, threads=threads, frames=frames, reference=reference,
            has_v=has_v, has_a=has_a,
        )
        return (
            None, None, None,
            qb if ad.is_undefined_primal(dq) else None,
            vb if (has_v and ad.is_undefined_primal(dv)) else None,
            ab if (has_a and ad.is_undefined_primal(da)) else None,
        )

    ad.primitive_jvps[frame_kinematics_p] = _fk_jvp
    ad.primitive_transposes[frame_kinematics_jvp_p] = _fk_jvp_transpose

    # ==========================================================================================
    # 2. FRAME & BODY JACOBIANS (native columns-contiguous: (B, F, nv, 6))
    # ==========================================================================================

    def _make_target_jacobian_family(name: str, target_base: str):
        p = jcore.Primitive(f"articulus_{name}")
        p.def_abstract_eval(
            lambda qv, qc, *, model_ref, threads, targets, reference: ShapedArray(
                (qv.shape[0], len(targets), model_ref.nv, 6), qv.dtype
            )
        )
        _register_model_ffi(
            p,
            f"articulus.{target_base}",
            drop_indices=(1,),
            extra_attr_fn=lambda e: {
                "targets": np.asarray(e["targets"], dtype=np.int32),
                "reference": int(e["reference"]),
            },
        )

        p_jvp = jcore.Primitive(f"articulus_{name}_jvp")
        p_jvp.def_abstract_eval(
            lambda q, dq, *, model_ref, threads, targets, reference, group_count: ShapedArray(
                (dq.shape[0], len(targets), model_ref.nv, 6), q.dtype
            )
        )
        _register_model_ffi(
            p_jvp,
            f"articulus.{target_base}_jvp",
            extra_attr_fn=lambda e: {
                "targets": np.asarray(e["targets"], dtype=np.int32),
                "reference": int(e["reference"]),
                "group_count": int(e["group_count"]),
            },
            register_batcher=False,
        )
        batching.primitive_batchers[p_jvp] = _make_jvp_group_batcher(
            p_jvp, p_jvp, num_primals=1, self_grouped=True
        )

        p_vjp = jcore.Primitive(f"articulus_{name}_vjp")
        p_vjp.def_abstract_eval(
            lambda q, bar, *, model_ref, threads, targets, reference: ShapedArray(
                (q.shape[0], model_ref.nv), q.dtype
            )
        )
        _register_model_ffi(
            p_vjp,
            f"articulus.{target_base}_vjp",
            extra_attr_fn=lambda e: {
                "targets": np.asarray(e["targets"], dtype=np.int32),
                "reference": int(e["reference"]),
            },
        )

        p_val_jvp = jcore.Primitive(f"articulus_{name}_val_jvp")
        p_val_jvp.multiple_results = True
        p_val_jvp.def_abstract_eval(
            lambda q, dq, *, model_ref, threads, targets, reference: (
                ShapedArray((q.shape[0], len(targets), model_ref.nv, 6), q.dtype),
                ShapedArray((q.shape[0], len(targets), model_ref.nv, 6), q.dtype),
            )
        )
        _register_model_ffi(
            p_val_jvp,
            f"articulus.{target_base}_val_jvp",
            extra_attr_fn=lambda e: {
                "targets": np.asarray(e["targets"], dtype=np.int32),
                "reference": int(e["reference"]),
            },
            register_batcher=False,
        )
        _register_kin_val_jvp_rules(
            p_val_jvp,
            p,
            p_jvp,
            n_primals=1,
            n_primal_outs=1,
            jvp_extra_params={"group_count": 1},
        )

        def _jvp(primals, tangents, *, model_ref, threads, targets, reference):
            qv, qc = primals
            _dqv, dqc = tangents
            if _is_zero(dqc):
                J = p.bind(qv, qc, model_ref=model_ref, threads=threads, targets=targets, reference=reference)
                return J, _zero_like(J)
            if _can_fuse_kin((dqc,)):
                return p_val_jvp.bind(
                    qv, dqc, model_ref=model_ref, threads=threads, targets=targets, reference=reference
                )
            J = p.bind(qv, qc, model_ref=model_ref, threads=threads, targets=targets, reference=reference)
            dJ = p_jvp.bind(
                qv, dqc, model_ref=model_ref, threads=threads, targets=targets, reference=reference,
                group_count=1,
            )
            return J, dJ

        def _transpose(ct, q, dq, *, model_ref, threads, targets, reference, group_count):
            assert group_count == 1
            if not ad.is_undefined_primal(dq):
                return (None, None)
            if _is_zero(ct):
                return (None, ad.Zero(dq.aval))
            qb = p_vjp.bind(
                q, ct, model_ref=model_ref, threads=threads, targets=targets, reference=reference
            )
            return (None, qb)

        ad.primitive_jvps[p] = _jvp
        ad.primitive_transposes[p_jvp] = _transpose
        return p, p_jvp, p_vjp

    frame_jacobian_p, frame_jacobian_jvp_p, frame_jacobian_vjp_p = _make_target_jacobian_family(
        "frame_jacobian", "frame_jacobian"
    )
    body_jacobian_p, body_jacobian_jvp_p, body_jacobian_vjp_p = _make_target_jacobian_family(
        "body_jacobian", "body_jacobian"
    )

    # ==========================================================================================
    # 3. CENTER OF MASS & COM JACOBIAN
    # ==========================================================================================

    center_of_mass_p = jcore.Primitive("articulus_center_of_mass")
    center_of_mass_p.multiple_results = True
    center_of_mass_p.def_abstract_eval(
        lambda qv, qc, v, a, *, model_ref, threads, level: (
            ShapedArray((qv.shape[0], 3), qv.dtype),
            ShapedArray((qv.shape[0], 3), qv.dtype) if level >= 1 else ShapedArray((0,), qv.dtype),
            ShapedArray((qv.shape[0], 3), qv.dtype) if level >= 2 else ShapedArray((0,), qv.dtype),
        )
    )
    _register_model_ffi(
        center_of_mass_p,
        "articulus.center_of_mass",
        drop_indices=(1,),
        opt_indices=(2, 3),
        extra_attr_fn=lambda e: {"level": int(e["level"])},
    )

    center_of_mass_jvp_p = jcore.Primitive("articulus_center_of_mass_jvp")
    center_of_mass_jvp_p.multiple_results = True
    center_of_mass_jvp_p.def_abstract_eval(
        lambda q, v, a, dq, dv, da, *, model_ref, threads, level, group_count: (
            ShapedArray((dq.shape[0], 3), q.dtype),
            ShapedArray((dq.shape[0], 3), q.dtype) if level >= 1 else ShapedArray((0,), q.dtype),
            ShapedArray((dq.shape[0], 3), q.dtype) if level >= 2 else ShapedArray((0,), q.dtype),
        )
    )
    _register_model_ffi(
        center_of_mass_jvp_p,
        "articulus.center_of_mass_jvp",
        opt_indices=(1, 2, 4, 5),
        extra_attr_fn=lambda e: {"level": int(e["level"]), "group_count": int(e["group_count"])},
        register_batcher=False,
    )
    batching.primitive_batchers[center_of_mass_jvp_p] = _make_jvp_group_batcher(
        center_of_mass_jvp_p,
        center_of_mass_jvp_p,
        num_primals=3,
        opt_indices=(1, 2, 4, 5),
        self_grouped=True,
    )

    center_of_mass_vjp_p = jcore.Primitive("articulus_center_of_mass_vjp")
    center_of_mass_vjp_p.multiple_results = True
    center_of_mass_vjp_p.def_abstract_eval(
        lambda q, v, a, cb, vb, ab, *, model_ref, threads, level: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype) if level >= 1 else ShapedArray((0,), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype) if level >= 2 else ShapedArray((0,), q.dtype),
        )
    )
    _register_model_ffi(
        center_of_mass_vjp_p,
        "articulus.center_of_mass_vjp",
        opt_indices=(1, 2, 3, 4, 5),
        extra_attr_fn=lambda e: {"level": int(e["level"])},
    )

    center_of_mass_val_jvp_p = jcore.Primitive("articulus_center_of_mass_val_jvp")
    center_of_mass_val_jvp_p.multiple_results = True
    center_of_mass_val_jvp_p.def_abstract_eval(
        lambda q, v, a, dq, dv, da, *, model_ref, threads, level: (
            ShapedArray((q.shape[0], 3), q.dtype),
            ShapedArray((q.shape[0], 3), q.dtype) if level >= 1 else ShapedArray((0,), q.dtype),
            ShapedArray((q.shape[0], 3), q.dtype) if level >= 2 else ShapedArray((0,), q.dtype),
            ShapedArray((q.shape[0], 3), q.dtype),
            ShapedArray((q.shape[0], 3), q.dtype) if level >= 1 else ShapedArray((0,), q.dtype),
            ShapedArray((q.shape[0], 3), q.dtype) if level >= 2 else ShapedArray((0,), q.dtype),
        )
    )
    _register_model_ffi(
        center_of_mass_val_jvp_p,
        "articulus.center_of_mass_val_jvp",
        opt_indices=(1, 2, 4, 5),
        extra_attr_fn=lambda e: {"level": int(e["level"])},
        register_batcher=False,
    )
    _register_kin_val_jvp_rules(
        center_of_mass_val_jvp_p,
        center_of_mass_p,
        center_of_mass_jvp_p,
        n_primals=3,
        n_primal_outs=3,
        opt_indices=(1, 2, 4, 5),
        jvp_extra_params={"group_count": 1},
    )

    def _com_jvp(primals, tangents, *, model_ref, threads, level):
        qv, qc, v, a = primals
        _dqv, dqc, dv, da = tangents
        if _is_zero(dqc) and (level < 1 or _is_zero(dv)) and (level < 2 or _is_zero(da)):
            c, cv, ca = center_of_mass_p.bind(
                qv, qc, v, a, model_ref=model_ref, threads=threads, level=level
            )
            return (c, cv, ca), (_zero_like(c), _zero_like(cv), _zero_like(ca))
        dq_in = _mat_t(dqc, qc)
        dv_in = _mat_t(dv, v) if level >= 1 else v
        da_in = _mat_t(da, a) if level >= 2 else a
        if _can_fuse_kin((dqc,) + ((dv,) if level >= 1 else ()) + ((da,) if level >= 2 else ())):
            c, cv, ca, dc, dcv, dca = center_of_mass_val_jvp_p.bind(
                qv, v, a, dq_in, dv_in, da_in,
                model_ref=model_ref, threads=threads, level=level,
            )
            return (c, cv, ca), (
                dc,
                dcv if level >= 1 else _zero_like(cv),
                dca if level >= 2 else _zero_like(ca),
            )
        c, cv, ca = center_of_mass_p.bind(
            qv, qc, v, a, model_ref=model_ref, threads=threads, level=level
        )
        dc, dcv, dca = center_of_mass_jvp_p.bind(
            qv, v, a, dq_in, dv_in, da_in,
            model_ref=model_ref, threads=threads, level=level, group_count=1,
        )
        return (c, cv, ca), (
            dc,
            dcv if level >= 1 else _zero_like(cv),
            dca if level >= 2 else _zero_like(ca),
        )

    def _com_jvp_transpose(cts, q, v, a, dq, dv, da, *, model_ref, threads, level, group_count):
        assert group_count == 1
        cb, vb_ct, ab_ct = cts
        if _is_zero(cb) and (level < 1 or _is_zero(vb_ct)) and (level < 2 or _is_zero(ab_ct)):
            return (
                None, None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                ad.Zero(da.aval) if ad.is_undefined_primal(da) else None,
            )
        dt = q.dtype
        cb_in = _empty(dt) if _is_zero(cb) else cb
        vb_in = _empty(dt) if (level < 1 or _is_zero(vb_ct)) else vb_ct
        ab_in = _empty(dt) if (level < 2 or _is_zero(ab_ct)) else ab_ct
        qb, vb, ab = center_of_mass_vjp_p.bind(
            q, v, a, cb_in, vb_in, ab_in, model_ref=model_ref, threads=threads, level=level
        )
        return (
            None, None, None,
            qb if ad.is_undefined_primal(dq) else None,
            vb if (level >= 1 and ad.is_undefined_primal(dv)) else None,
            ab if (level >= 2 and ad.is_undefined_primal(da)) else None,
        )

    ad.primitive_jvps[center_of_mass_p] = _com_jvp
    ad.primitive_transposes[center_of_mass_jvp_p] = _com_jvp_transpose

    # COM Jacobian: (B, nv, 3) native columns-contiguous
    center_of_mass_jacobian_p = jcore.Primitive("articulus_center_of_mass_jacobian")
    center_of_mass_jacobian_p.def_abstract_eval(
        lambda qv, qc, *, model_ref, threads: ShapedArray((qv.shape[0], model_ref.nv, 3), qv.dtype)
    )
    _register_model_ffi(
        center_of_mass_jacobian_p, "articulus.center_of_mass_jacobian", drop_indices=(1,)
    )

    center_of_mass_jacobian_jvp_p = jcore.Primitive("articulus_center_of_mass_jacobian_jvp")
    center_of_mass_jacobian_jvp_p.def_abstract_eval(
        lambda q, dq, *, model_ref, threads, group_count: ShapedArray(
            (dq.shape[0], model_ref.nv, 3), q.dtype
        )
    )
    _register_model_ffi(
        center_of_mass_jacobian_jvp_p,
        "articulus.center_of_mass_jacobian_jvp",
        extra_attr_fn=lambda e: {"group_count": int(e["group_count"])},
        register_batcher=False,
    )
    batching.primitive_batchers[center_of_mass_jacobian_jvp_p] = _make_jvp_group_batcher(
        center_of_mass_jacobian_jvp_p, center_of_mass_jacobian_jvp_p, num_primals=1, self_grouped=True
    )

    center_of_mass_jacobian_vjp_p = jcore.Primitive("articulus_center_of_mass_jacobian_vjp")
    center_of_mass_jacobian_vjp_p.def_abstract_eval(
        lambda q, bar, *, model_ref, threads: ShapedArray((q.shape[0], model_ref.nv), q.dtype)
    )
    _register_model_ffi(center_of_mass_jacobian_vjp_p, "articulus.center_of_mass_jacobian_vjp")

    center_of_mass_jacobian_val_jvp_p = jcore.Primitive("articulus_center_of_mass_jacobian_val_jvp")
    center_of_mass_jacobian_val_jvp_p.multiple_results = True
    center_of_mass_jacobian_val_jvp_p.def_abstract_eval(
        lambda q, dq, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv, 3), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv, 3), q.dtype),
        )
    )
    _register_model_ffi(
        center_of_mass_jacobian_val_jvp_p,
        "articulus.center_of_mass_jacobian_val_jvp",
        register_batcher=False,
    )
    _register_kin_val_jvp_rules(
        center_of_mass_jacobian_val_jvp_p,
        center_of_mass_jacobian_p,
        center_of_mass_jacobian_jvp_p,
        n_primals=1,
        n_primal_outs=1,
        jvp_extra_params={"group_count": 1},
    )

    def _com_jac_jvp(primals, tangents, *, model_ref, threads):
        qv, qc = primals
        _dqv, dqc = tangents
        if _is_zero(dqc):
            J = center_of_mass_jacobian_p.bind(qv, qc, model_ref=model_ref, threads=threads)
            return J, _zero_like(J)
        if _can_fuse_kin((dqc,)):
            return center_of_mass_jacobian_val_jvp_p.bind(
                qv, dqc, model_ref=model_ref, threads=threads
            )
        J = center_of_mass_jacobian_p.bind(qv, qc, model_ref=model_ref, threads=threads)
        dJ = center_of_mass_jacobian_jvp_p.bind(
            qv, dqc, model_ref=model_ref, threads=threads, group_count=1
        )
        return J, dJ

    def _com_jac_transpose(ct, q, dq, *, model_ref, threads, group_count):
        assert group_count == 1
        if not ad.is_undefined_primal(dq):
            return (None, None)
        if _is_zero(ct):
            return (None, ad.Zero(dq.aval))
        return (None, center_of_mass_jacobian_vjp_p.bind(q, ct, model_ref=model_ref, threads=threads))

    ad.primitive_jvps[center_of_mass_jacobian_p] = _com_jac_jvp
    ad.primitive_transposes[center_of_mass_jacobian_jvp_p] = _com_jac_transpose

    # ==========================================================================================
    # 4. CONFIGURATION OPS: integrate & difference
    # ==========================================================================================

    integrate_p = jcore.Primitive("articulus_integrate")
    integrate_p.multiple_results = True
    integrate_p.def_abstract_eval(
        lambda qv, qc, v, *, model_ref, threads, dt: (
            ShapedArray((qv.shape[0], model_ref.nq), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
        )
    )
    integrate_p.def_impl(partial(xla.apply_primitive, integrate_p))

    def _make_integrate_lowering(platform: str):
        def _rule(ctx, qv, qc, v, *, model_ref, threads, dt):
            (qn_val,) = ffi_lower(
                "articulus.integrate",
                ctx,
                (qv, v),
                platform=platform,
                model_ref=model_ref,
                avals_in=(ctx.avals_in[0], ctx.avals_in[2]),
                avals_out=(ctx.avals_out[0],),
                extra_attrs={"threads": threads, "dt": float(dt)},
            )
            if not model_ref.layout.requires_configuration:
                qn_car = qn_val
            else:
                car_ctx = ctx.replace(avals_in=[ctx.avals_out[0]], avals_out=[ctx.avals_out[1]])
                (qn_car,) = mlir.lower_fun(
                    make_step_carrier_fn(model_ref), multiple_results=False
                )(car_ctx, qn_val)
            return (qn_val, qn_car)

        return _rule

    mlir.register_lowering(integrate_p, _make_integrate_lowering("cpu"), platform="cpu")
    mlir.register_lowering(integrate_p, _make_integrate_lowering("cuda"), platform="cuda")
    batching.primitive_batchers[integrate_p] = _make_batcher(integrate_p)

    integrate_jvp_p = jcore.Primitive("articulus_integrate_jvp")
    integrate_jvp_p.def_abstract_eval(
        lambda q, v, dq, dv, *, model_ref, threads, dt: ShapedArray(
            (q.shape[0], model_ref.nv), q.dtype
        )
    )
    _register_model_ffi(
        integrate_jvp_p, "articulus.integrate_jvp", extra_attr_fn=lambda e: {"dt": float(e["dt"])}
    )

    integrate_vjp_p = jcore.Primitive("articulus_integrate_vjp")
    integrate_vjp_p.multiple_results = True
    integrate_vjp_p.def_abstract_eval(
        lambda q, v, qnb, *, model_ref, threads, dt: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(
        integrate_vjp_p, "articulus.integrate_vjp", extra_attr_fn=lambda e: {"dt": float(e["dt"])}
    )

    integrate_val_jvp_p = jcore.Primitive("articulus_integrate_val_jvp")
    integrate_val_jvp_p.multiple_results = True
    integrate_val_jvp_p.def_abstract_eval(
        lambda q, v, dq, dv, *, model_ref, threads, dt: (
            ShapedArray((q.shape[0], model_ref.nq), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    integrate_val_jvp_p.def_impl(partial(xla.apply_primitive, integrate_val_jvp_p))

    def _make_integrate_val_jvp_lowering(platform: str):
        def _rule(ctx, q, v, dq, dv, *, model_ref, threads, dt):
            qn_val, dqn = ffi_lower(
                "articulus.integrate_val_jvp",
                ctx,
                (q, v, dq, dv),
                platform=platform,
                model_ref=model_ref,
                avals_out=(ctx.avals_out[0], ctx.avals_out[2]),
                extra_attrs={"threads": threads, "dt": float(dt)},
            )
            if not model_ref.layout.requires_configuration:
                qn_car = qn_val
            else:
                car_ctx = ctx.replace(avals_in=[ctx.avals_out[0]], avals_out=[ctx.avals_out[1]])
                (qn_car,) = mlir.lower_fun(
                    make_step_carrier_fn(model_ref), multiple_results=False
                )(car_ctx, qn_val)
            return (qn_val, qn_car, dqn)

        return _rule

    mlir.register_lowering(integrate_val_jvp_p, _make_integrate_val_jvp_lowering("cpu"), platform="cpu")
    mlir.register_lowering(integrate_val_jvp_p, _make_integrate_val_jvp_lowering("cuda"), platform="cuda")
    _register_kin_val_jvp_rules(
        integrate_val_jvp_p,
        integrate_p,
        integrate_jvp_p,
        n_primals=2,
        n_primal_outs=2,
    )

    def _integrate_jvp(primals, tangents, *, model_ref, threads, dt):
        qv, qc, v = primals
        _dqv, dqc, dv = tangents
        if _is_zero(dqc) and _is_zero(dv):
            qn_val, qn_car = integrate_p.bind(qv, qc, v, model_ref=model_ref, threads=threads, dt=dt)
            return (qn_val, qn_car), (_zero_like(qn_val), _zero_like(qn_car))
        if _can_fuse_kin((dqc, dv)):
            qn_val, qn_car, dqn = integrate_val_jvp_p.bind(
                qv, v, _mat_t(dqc, qc), _mat_t(dv, v), model_ref=model_ref, threads=threads, dt=dt
            )
            return (qn_val, qn_car), (_zero_like(qn_val), dqn)
        qn_val, qn_car = integrate_p.bind(qv, qc, v, model_ref=model_ref, threads=threads, dt=dt)
        dqn = integrate_jvp_p.bind(
            qv, v, _mat_t(dqc, qc), _mat_t(dv, v), model_ref=model_ref, threads=threads, dt=dt
        )
        return (qn_val, qn_car), (_zero_like(qn_val), dqn)

    def _integrate_transpose(ct, q, v, dq, dv, *, model_ref, threads, dt):
        if _is_zero(ct):
            return (
                None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
            )
        qb, vb = integrate_vjp_p.bind(q, v, ct, model_ref=model_ref, threads=threads, dt=dt)
        return (
            None, None,
            qb if ad.is_undefined_primal(dq) else None,
            vb if ad.is_undefined_primal(dv) else None,
        )

    ad.primitive_jvps[integrate_p] = _integrate_jvp
    ad.primitive_transposes[integrate_jvp_p] = _integrate_transpose

    difference_p = jcore.Primitive("articulus_difference")
    difference_p.def_abstract_eval(
        lambda q0v, q0c, q1v, q1c, *, model_ref, threads: ShapedArray(
            (q0v.shape[0], model_ref.nv), q0v.dtype
        )
    )
    _register_model_ffi(difference_p, "articulus.difference", drop_indices=(1, 3))

    difference_jvp_p = jcore.Primitive("articulus_difference_jvp")
    difference_jvp_p.def_abstract_eval(
        lambda q0, q1, dq0, dq1, *, model_ref, threads: ShapedArray(
            (q0.shape[0], model_ref.nv), q0.dtype
        )
    )
    _register_model_ffi(difference_jvp_p, "articulus.difference_jvp")

    difference_vjp_p = jcore.Primitive("articulus_difference_vjp")
    difference_vjp_p.multiple_results = True
    difference_vjp_p.def_abstract_eval(
        lambda q0, q1, vb, *, model_ref, threads: (
            ShapedArray((q0.shape[0], model_ref.nv), q0.dtype),
            ShapedArray((q0.shape[0], model_ref.nv), q0.dtype),
        )
    )
    _register_model_ffi(difference_vjp_p, "articulus.difference_vjp")

    difference_val_jvp_p = jcore.Primitive("articulus_difference_val_jvp")
    difference_val_jvp_p.multiple_results = True
    difference_val_jvp_p.def_abstract_eval(
        lambda q0, q1, dq0, dq1, *, model_ref, threads: (
            ShapedArray((q0.shape[0], model_ref.nv), q0.dtype),
            ShapedArray((q0.shape[0], model_ref.nv), q0.dtype),
        )
    )
    _register_model_ffi(
        difference_val_jvp_p, "articulus.difference_val_jvp", register_batcher=False
    )
    _register_kin_val_jvp_rules(
        difference_val_jvp_p,
        difference_p,
        difference_jvp_p,
        n_primals=2,
        n_primal_outs=1,
        primal_in_fn=lambda ps: [ps[0], ps[0], ps[1], ps[1]],
    )

    def _difference_jvp(primals, tangents, *, model_ref, threads):
        q0v, q0c, q1v, q1c = primals
        _dq0v, dq0c, _dq1v, dq1c = tangents
        if _is_zero(dq0c) and _is_zero(dq1c):
            v = difference_p.bind(q0v, q0c, q1v, q1c, model_ref=model_ref, threads=threads)
            return v, _zero_like(v)
        if _can_fuse_kin((dq0c, dq1c)):
            return difference_val_jvp_p.bind(
                q0v, q1v, _mat_t(dq0c, q0c), _mat_t(dq1c, q1c),
                model_ref=model_ref, threads=threads,
            )
        v = difference_p.bind(q0v, q0c, q1v, q1c, model_ref=model_ref, threads=threads)
        dv = difference_jvp_p.bind(
            q0v, q1v, _mat_t(dq0c, q0c), _mat_t(dq1c, q1c), model_ref=model_ref, threads=threads
        )
        return v, dv

    def _difference_transpose(ct, q0, q1, dq0, dq1, *, model_ref, threads):
        if _is_zero(ct):
            return (
                None, None,
                ad.Zero(dq0.aval) if ad.is_undefined_primal(dq0) else None,
                ad.Zero(dq1.aval) if ad.is_undefined_primal(dq1) else None,
            )
        q0b, q1b = difference_vjp_p.bind(q0, q1, ct, model_ref=model_ref, threads=threads)
        return (
            None, None,
            q0b if ad.is_undefined_primal(dq0) else None,
            q1b if ad.is_undefined_primal(dq1) else None,
        )

    ad.primitive_jvps[difference_p] = _difference_jvp
    ad.primitive_transposes[difference_jvp_p] = _difference_transpose

    # ==========================================================================================
    # 5. CENTROIDAL DYNAMICS
    # ==========================================================================================

    def _make_q_arg_family(name: str, out_shape_fn, arg_dim_fn, *, kept_shape_fn=None):
        """Generic 2-input (q, x) -> y primitive family with JVP and VJP."""
        p = jcore.Primitive(f"articulus_{name}")
        p.def_abstract_eval(
            lambda qv, qc, x, *, model_ref, threads: ShapedArray(
                (qv.shape[0], *out_shape_fn(model_ref)), qv.dtype
            )
        )
        _register_model_ffi(p, f"articulus.{name}", drop_indices=(1,))

        p_vjp = jcore.Primitive(f"articulus_{name}_vjp")
        p_vjp.multiple_results = True
        p_vjp.def_abstract_eval(
            lambda q, x, bar, *, model_ref, threads: (
                ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                ShapedArray((q.shape[0], arg_dim_fn(model_ref)), q.dtype),
            )
        )
        _register_model_ffi(p_vjp, f"articulus.{name}_vjp")

        if kept_shape_fn is not None:
            p_keep = jcore.Primitive(f"articulus_{name}_keep")
            p_keep.multiple_results = True
            p_keep.def_abstract_eval(
                lambda qv, qc, x, *, model_ref, threads: (
                    ShapedArray((qv.shape[0], *out_shape_fn(model_ref)), qv.dtype),
                    ShapedArray((qv.shape[0], *kept_shape_fn(model_ref)), qv.dtype),
                )
            )
            _register_model_ffi(p_keep, f"articulus.{name}_keep", drop_indices=(1,))

            p_jvp = jcore.Primitive(f"articulus_{name}_jvp")
            p_jvp.def_abstract_eval(
                lambda q, x, kept, dq, dx, *, model_ref, threads: ShapedArray(
                    (q.shape[0], *out_shape_fn(model_ref)), q.dtype
                )
            )
            _register_model_ffi(p_jvp, f"articulus.{name}_jvp", drop_indices=(2,))

            p_vjp_kept = jcore.Primitive(f"articulus_{name}_vjp_kept")
            p_vjp_kept.multiple_results = True
            p_vjp_kept.def_abstract_eval(
                lambda q, x, kept, bar, *, model_ref, threads: (
                    ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                    ShapedArray((q.shape[0], arg_dim_fn(model_ref)), q.dtype),
                )
            )
            _register_model_ffi(p_vjp_kept, f"articulus.{name}_vjp_kept")
            _vjp_kept_default = _make_batcher(p_vjp_kept)
            _vjp_default = _make_batcher(p_vjp)

            def _vjp_kept_batcher(vals, bdims, **params):
                if bdims[2] is None:
                    return _vjp_default(vals[:2] + vals[3:], bdims[:2] + bdims[3:], **params)
                return _vjp_kept_default(vals, bdims, **params)

            batching.primitive_batchers[p_vjp_kept] = _vjp_kept_batcher

            p_val_jvp = jcore.Primitive(f"articulus_{name}_val_jvp")
            p_val_jvp.multiple_results = True
            p_val_jvp.def_abstract_eval(
                lambda q, x, dq, dx, *, model_ref, threads: (
                    ShapedArray((q.shape[0], *out_shape_fn(model_ref)), q.dtype),
                    ShapedArray((q.shape[0], *out_shape_fn(model_ref)), q.dtype),
                )
            )
            _register_model_ffi(p_val_jvp, f"articulus.{name}_val_jvp")

            import jax
            from jax._src.core import Var as _Var
            from jax._src.interpreters import partial_eval as _pe

            _val_jvp_fallback = _make_batcher(p_val_jvp)

            def _val_jvp_batcher(vals, bdims, **params):
                prim_vals, tang_vals = vals[:2], vals[2:]
                prim_bdims, tang_bdims = bdims[:2], bdims[2:]
                if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
                    y, kept = p_keep.bind(prim_vals[0], prim_vals[1], prim_vals[1], **params)
                    dy = jax.vmap(
                        lambda *ts: p_jvp.bind(*prim_vals, kept, *ts, **params),
                        in_axes=tang_bdims,
                    )(*tang_vals)
                    return (y, dy), (None, 0)
                return _val_jvp_fallback(vals, bdims, **params)

            batching.primitive_batchers[p_val_jvp] = _val_jvp_batcher

            def _val_jvp_pe_rule(saveable, unks_in, inst_in, eqn):
                if not any(unks_in):
                    return eqn, None, [False, False], [False, False], []
                if any(unks_in[:2]):
                    res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _Var)]
                    return None, eqn, [True, True], [True, True], res
                prim_ins, tang_ins = list(eqn.invars[:2]), list(eqn.invars[2:])
                y_out, dy_out = eqn.outvars[0], eqn.outvars[1]
                kept_var = _Var(ShapedArray((prim_ins[0].aval.shape[0], *kept_shape_fn(eqn.params["model_ref"])), prim_ins[0].aval.dtype))
                eqn1 = eqn.replace(primitive=p_keep, invars=[prim_ins[0], prim_ins[1], prim_ins[1]], outvars=[y_out, kept_var])
                eqn2 = eqn.replace(primitive=p_jvp, invars=[*prim_ins, kept_var, *tang_ins], outvars=[dy_out])
                res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _Var)]
                res.append(kept_var)
                return eqn1, eqn2, [False, True], [False, True], res

            _pe.partial_eval_jaxpr_custom_rules[p_val_jvp] = _val_jvp_pe_rule

            def _can_fuse(prims, tans) -> bool:
                for t in tans:
                    if _is_zero(t):
                        continue
                    cur = t
                    while cur is not None:
                        if isinstance(cur, pe.JaxprTracer):
                            return False
                        cur = getattr(cur, "val", None)
                return True

            def _jvp(primals, tangents, *, model_ref, threads):
                qv, qc, x = primals
                _dqv, dqc, dx = tangents
                if _is_zero(dqc) and _is_zero(dx):
                    y = p.bind(qv, qc, x, model_ref=model_ref, threads=threads)
                    return y, _zero_like(y)
                if _can_fuse((qv, x), (dqc, dx)):
                    return p_val_jvp.bind(
                        qv, x, _mat_t(dqc, qc), _mat_t(dx, x),
                        model_ref=model_ref, threads=threads,
                    )
                y, kept = p_keep.bind(qv, qc, x, model_ref=model_ref, threads=threads)
                dy = p_jvp.bind(
                    qv, x, kept, _mat_t(dqc, qc), _mat_t(dx, x),
                    model_ref=model_ref, threads=threads,
                )
                return y, dy

            def _transpose(ct, q, x, kept, dq, dx, *, model_ref, threads):
                if _is_zero(ct):
                    return (
                        None, None, None,
                        ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                        ad.Zero(dx.aval) if ad.is_undefined_primal(dx) else None,
                    )
                qb, xb = p_vjp_kept.bind(q, x, kept, ct, model_ref=model_ref, threads=threads)
                return (
                    None, None, None,
                    qb if ad.is_undefined_primal(dq) else None,
                    xb if ad.is_undefined_primal(dx) else None,
                )
        else:
            p_jvp = jcore.Primitive(f"articulus_{name}_jvp")
            p_jvp.def_abstract_eval(
                lambda q, x, dq, dx, *, model_ref, threads: ShapedArray(
                    (q.shape[0], *out_shape_fn(model_ref)), q.dtype
                )
            )
            _register_model_ffi(p_jvp, f"articulus.{name}_jvp")

            p_val_jvp = jcore.Primitive(f"articulus_{name}_val_jvp")
            p_val_jvp.multiple_results = True
            p_val_jvp.def_abstract_eval(
                lambda q, x, dq, dx, *, model_ref, threads: (
                    ShapedArray((q.shape[0], *out_shape_fn(model_ref)), q.dtype),
                    ShapedArray((q.shape[0], *out_shape_fn(model_ref)), q.dtype),
                )
            )
            _register_model_ffi(p_val_jvp, f"articulus.{name}_val_jvp", register_batcher=False)
            _register_kin_val_jvp_rules(
                p_val_jvp, p, p_jvp, n_primals=2, n_primal_outs=1
            )

            def _jvp(primals, tangents, *, model_ref, threads):
                qv, qc, x = primals
                _dqv, dqc, dx = tangents
                if _is_zero(dqc) and _is_zero(dx):
                    y = p.bind(qv, qc, x, model_ref=model_ref, threads=threads)
                    return y, _zero_like(y)
                if _can_fuse_kin((dqc, dx)):
                    return p_val_jvp.bind(
                        qv, x, _mat_t(dqc, qc), _mat_t(dx, x),
                        model_ref=model_ref, threads=threads,
                    )
                y = p.bind(qv, qc, x, model_ref=model_ref, threads=threads)
                dy = p_jvp.bind(
                    qv, x, _mat_t(dqc, qc), _mat_t(dx, x), model_ref=model_ref, threads=threads
                )
                return y, dy

            def _transpose(ct, q, x, dq, dx, *, model_ref, threads):
                if _is_zero(ct):
                    return (
                        None, None,
                        ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                        ad.Zero(dx.aval) if ad.is_undefined_primal(dx) else None,
                    )
                qb, xb = p_vjp.bind(q, x, ct, model_ref=model_ref, threads=threads)
                return (
                    None, None,
                    qb if ad.is_undefined_primal(dq) else None,
                    xb if ad.is_undefined_primal(dx) else None,
                )

        ad.primitive_jvps[p] = _jvp
        ad.primitive_transposes[p_jvp] = _transpose
        return p, p_jvp, p_vjp

    def _make_q_v_arg_family(name: str, out_shape_fn, arg_dim_fn, *, kept_shape_fn=None):
        """Generic 3-input (q, v, x) -> y primitive family with JVP and VJP."""
        p = jcore.Primitive(f"articulus_{name}")
        p.def_abstract_eval(
            lambda qv, qc, v, x, *, model_ref, threads: ShapedArray(
                (qv.shape[0], *out_shape_fn(model_ref)), qv.dtype
            )
        )
        _register_model_ffi(p, f"articulus.{name}", drop_indices=(1,))

        p_vjp = jcore.Primitive(f"articulus_{name}_vjp")
        p_vjp.multiple_results = True
        p_vjp.def_abstract_eval(
            lambda q, v, x, bar, *, model_ref, threads: (
                ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                ShapedArray((q.shape[0], arg_dim_fn(model_ref)), q.dtype),
            )
        )
        _register_model_ffi(p_vjp, f"articulus.{name}_vjp")

        p_val_jvp = jcore.Primitive(f"articulus_{name}_val_jvp")
        p_val_jvp.multiple_results = True
        p_val_jvp.def_abstract_eval(
            lambda q, v, x, dq, dv, dx, *, model_ref, threads: (
                ShapedArray((q.shape[0], *out_shape_fn(model_ref)), q.dtype),
                ShapedArray((q.shape[0], *out_shape_fn(model_ref)), q.dtype),
            )
        )
        _register_model_ffi(p_val_jvp, f"articulus.{name}_val_jvp", register_batcher=False)

        if kept_shape_fn is not None:
            p_keep = jcore.Primitive(f"articulus_{name}_keep")
            p_keep.multiple_results = True
            p_keep.def_abstract_eval(
                lambda qv, qc, v, x, *, model_ref, threads: (
                    ShapedArray((qv.shape[0], *out_shape_fn(model_ref)), qv.dtype),
                    ShapedArray((qv.shape[0], *kept_shape_fn(model_ref)), qv.dtype),
                )
            )
            _register_model_ffi(p_keep, f"articulus.{name}_keep", drop_indices=(1,))

            p_jvp = jcore.Primitive(f"articulus_{name}_jvp")
            p_jvp.def_abstract_eval(
                lambda q, v, x, kept, dq, dv, dx, *, model_ref, threads: ShapedArray(
                    (q.shape[0], *out_shape_fn(model_ref)), q.dtype
                )
            )
            _register_model_ffi(p_jvp, f"articulus.{name}_jvp", drop_indices=(3,))

            p_vjp_kept = jcore.Primitive(f"articulus_{name}_vjp_kept")
            p_vjp_kept.multiple_results = True
            p_vjp_kept.def_abstract_eval(
                lambda q, v, x, kept, bar, *, model_ref, threads: (
                    ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                    ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                    ShapedArray((q.shape[0], arg_dim_fn(model_ref)), q.dtype),
                )
            )
            _register_model_ffi(p_vjp_kept, f"articulus.{name}_vjp_kept")
            _vjp_kept_default = _make_batcher(p_vjp_kept)
            _vjp_default = _make_batcher(p_vjp)

            def _vjp_kept_batcher(vals, bdims, **params):
                if bdims[3] is None:
                    return _vjp_default(vals[:3] + vals[4:], bdims[:3] + bdims[4:], **params)
                return _vjp_kept_default(vals, bdims, **params)

            batching.primitive_batchers[p_vjp_kept] = _vjp_kept_batcher

            _register_kin_val_jvp_rules(
                p_val_jvp,
                p_keep,
                p_jvp,
                n_primals=3,
                n_primal_outs=1,
                kept_aval_fn=lambda q_av, prm: ShapedArray(
                    (q_av.shape[0], *kept_shape_fn(prm["model_ref"])), q_av.dtype
                ),
            )

            def _jvp(primals, tangents, *, model_ref, threads):
                qv, qc, v, x = primals
                _dqv, dqc, dv, dx = tangents
                if _is_zero(dqc) and _is_zero(dv) and _is_zero(dx):
                    y = p.bind(qv, qc, v, x, model_ref=model_ref, threads=threads)
                    return y, _zero_like(y)
                if _can_fuse_kin((dqc, dv, dx)):
                    return p_val_jvp.bind(
                        qv, v, x, _mat_t(dqc, qc), _mat_t(dv, v), _mat_t(dx, x),
                        model_ref=model_ref, threads=threads,
                    )
                y, kept = p_keep.bind(qv, qc, v, x, model_ref=model_ref, threads=threads)
                dy = p_jvp.bind(
                    qv, v, x, kept, _mat_t(dqc, qc), _mat_t(dv, v), _mat_t(dx, x),
                    model_ref=model_ref, threads=threads,
                )
                return y, dy

            def _transpose(ct, q, v, x, kept, dq, dv, dx, *, model_ref, threads):
                if _is_zero(ct):
                    return (
                        None, None, None, None,
                        ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                        ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                        ad.Zero(dx.aval) if ad.is_undefined_primal(dx) else None,
                    )
                qb, vb, xb = p_vjp_kept.bind(q, v, x, kept, ct, model_ref=model_ref, threads=threads)
                return (
                    None, None, None, None,
                    qb if ad.is_undefined_primal(dq) else None,
                    vb if ad.is_undefined_primal(dv) else None,
                    xb if ad.is_undefined_primal(dx) else None,
                )
        else:
            p_jvp = jcore.Primitive(f"articulus_{name}_jvp")
            p_jvp.def_abstract_eval(
                lambda q, v, x, dq, dv, dx, *, model_ref, threads: ShapedArray(
                    (q.shape[0], *out_shape_fn(model_ref)), q.dtype
                )
            )
            _register_model_ffi(p_jvp, f"articulus.{name}_jvp")
            _register_kin_val_jvp_rules(
                p_val_jvp, p, p_jvp, n_primals=3, n_primal_outs=1
            )

            def _jvp(primals, tangents, *, model_ref, threads):
                qv, qc, v, x = primals
                _dqv, dqc, dv, dx = tangents
                if _is_zero(dqc) and _is_zero(dv) and _is_zero(dx):
                    y = p.bind(qv, qc, v, x, model_ref=model_ref, threads=threads)
                    return y, _zero_like(y)
                if _can_fuse_kin((dqc, dv, dx)):
                    return p_val_jvp.bind(
                        qv, v, x, _mat_t(dqc, qc), _mat_t(dv, v), _mat_t(dx, x),
                        model_ref=model_ref, threads=threads,
                    )
                y = p.bind(qv, qc, v, x, model_ref=model_ref, threads=threads)
                dy = p_jvp.bind(
                    qv, v, x, _mat_t(dqc, qc), _mat_t(dv, v), _mat_t(dx, x),
                    model_ref=model_ref, threads=threads,
                )
                return y, dy

            def _transpose(ct, q, v, x, dq, dv, dx, *, model_ref, threads):
                if _is_zero(ct):
                    return (
                        None, None, None,
                        ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                        ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                        ad.Zero(dx.aval) if ad.is_undefined_primal(dx) else None,
                    )
                qb, vb, xb = p_vjp.bind(q, v, x, ct, model_ref=model_ref, threads=threads)
                return (
                    None, None, None,
                    qb if ad.is_undefined_primal(dq) else None,
                    vb if ad.is_undefined_primal(dv) else None,
                    xb if ad.is_undefined_primal(dx) else None,
                )

        ad.primitive_jvps[p] = _jvp
        ad.primitive_transposes[p_jvp] = _transpose
        return p, p_jvp, p_vjp

    centroidal_momentum_p, centroidal_momentum_jvp_p, centroidal_momentum_vjp_p = (
        _make_q_arg_family(
            "centroidal_momentum", lambda _m: (6,), lambda m: m.nv, kept_shape_fn=lambda _m: (6,)
        )
    )
    centroidal_map_matvec_p, centroidal_map_matvec_jvp_p, centroidal_map_matvec_vjp_p = (
        _make_q_arg_family(
            "centroidal_map_matvec", lambda _m: (6,), lambda m: m.nv, kept_shape_fn=lambda _m: (6,)
        )
    )
    (
        centroidal_map_transpose_matvec_p,
        centroidal_map_transpose_matvec_jvp_p,
        centroidal_map_transpose_matvec_vjp_p,
    ) = _make_q_arg_family(
        "centroidal_map_transpose_matvec", lambda m: (m.nv,), lambda _m: 6,
        kept_shape_fn=lambda _m: (6,),
    )

    (
        centroidal_map_time_variation_p,
        centroidal_map_time_variation_jvp_p,
        centroidal_map_time_variation_vjp_p,
    ) = _make_q_arg_family(
        "centroidal_map_time_variation", lambda m: (m.nv, 6), lambda m: m.nv
    )

    (
        centroidal_momentum_time_variation_p,
        centroidal_momentum_time_variation_jvp_p,
        centroidal_momentum_time_variation_vjp_p,
    ) = _make_q_v_arg_family(
        "centroidal_momentum_time_variation", lambda _m: (6,), lambda m: m.nv,
        kept_shape_fn=lambda m: (30 * m.num_bodies + 6,),
    )
    (
        centroidal_map_time_variation_matvec_p,
        centroidal_map_time_variation_matvec_jvp_p,
        centroidal_map_time_variation_matvec_vjp_p,
    ) = _make_q_v_arg_family("centroidal_map_time_variation_matvec", lambda _m: (6,), lambda m: m.nv)
    (
        centroidal_map_time_variation_transpose_matvec_p,
        centroidal_map_time_variation_transpose_matvec_jvp_p,
        centroidal_map_time_variation_transpose_matvec_vjp_p,
    ) = _make_q_v_arg_family(
        "centroidal_map_time_variation_transpose_matvec", lambda m: (m.nv,), lambda _m: 6
    )

    # centroidal_map (without v): q -> A (B, nv, 6)
    centroidal_map_p = jcore.Primitive("articulus_centroidal_map")
    centroidal_map_p.def_abstract_eval(
        lambda qv, qc, *, model_ref, threads: ShapedArray((qv.shape[0], model_ref.nv, 6), qv.dtype)
    )
    _register_model_ffi(centroidal_map_p, "articulus.centroidal_map", drop_indices=(1,))

    centroidal_map_jvp_p = jcore.Primitive("articulus_centroidal_map_jvp")
    centroidal_map_jvp_p.def_abstract_eval(
        lambda q, dq, *, model_ref, threads: ShapedArray((q.shape[0], model_ref.nv, 6), q.dtype)
    )
    _register_model_ffi(centroidal_map_jvp_p, "articulus.centroidal_map_jvp")

    centroidal_map_vjp_p = jcore.Primitive("articulus_centroidal_map_vjp")
    centroidal_map_vjp_p.def_abstract_eval(
        lambda q, map_bar, inertia_bar, *, model_ref, threads: ShapedArray(
            (q.shape[0], model_ref.nv), q.dtype
        )
    )
    _register_model_ffi(
        centroidal_map_vjp_p, "articulus.centroidal_map_vjp", opt_indices=(1, 2)
    )

    centroidal_map_val_jvp_p = jcore.Primitive("articulus_centroidal_map_val_jvp")
    centroidal_map_val_jvp_p.multiple_results = True
    centroidal_map_val_jvp_p.def_abstract_eval(
        lambda q, dq, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv, 6), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv, 6), q.dtype),
        )
    )
    _register_model_ffi(
        centroidal_map_val_jvp_p, "articulus.centroidal_map_val_jvp", register_batcher=False
    )
    _register_kin_val_jvp_rules(
        centroidal_map_val_jvp_p,
        centroidal_map_p,
        centroidal_map_jvp_p,
        n_primals=1,
        n_primal_outs=1,
    )

    def _cmap_jvp(primals, tangents, *, model_ref, threads):
        qv, qc = primals
        _dqv, dqc = tangents
        if _is_zero(dqc):
            A = centroidal_map_p.bind(qv, qc, model_ref=model_ref, threads=threads)
            return A, _zero_like(A)
        if _can_fuse_kin((dqc,)):
            return centroidal_map_val_jvp_p.bind(qv, dqc, model_ref=model_ref, threads=threads)
        A = centroidal_map_p.bind(qv, qc, model_ref=model_ref, threads=threads)
        return A, centroidal_map_jvp_p.bind(qv, dqc, model_ref=model_ref, threads=threads)

    def _cmap_transpose(ct, q, dq, *, model_ref, threads):
        if not ad.is_undefined_primal(dq):
            return (None, None)
        if _is_zero(ct):
            return (None, ad.Zero(dq.aval))
        return (
            None,
            centroidal_map_vjp_p.bind(
                q, ct, _empty(q.dtype), model_ref=model_ref, threads=threads
            ),
        )

    ad.primitive_jvps[centroidal_map_p] = _cmap_jvp
    ad.primitive_transposes[centroidal_map_jvp_p] = _cmap_transpose

    # centroidal_map_state (with v): (q, v) -> (A (B, nv, 6), I (B, 6, 6), h (B, 6))
    centroidal_map_state_p = jcore.Primitive("articulus_centroidal_map_state")
    centroidal_map_state_p.multiple_results = True
    centroidal_map_state_p.def_abstract_eval(
        lambda qv, qc, v, *, model_ref, threads: (
            ShapedArray((qv.shape[0], model_ref.nv, 6), qv.dtype),
            ShapedArray((qv.shape[0], 6, 6), qv.dtype),
            ShapedArray((qv.shape[0], 6), qv.dtype),
        )
    )
    _register_model_ffi(centroidal_map_state_p, "articulus.centroidal_map_state", drop_indices=(1,))

    centroidal_map_state_jvp_p = jcore.Primitive("articulus_centroidal_map_state_jvp")
    centroidal_map_state_jvp_p.multiple_results = True
    centroidal_map_state_jvp_p.def_abstract_eval(
        lambda q, v, dq, dv, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv, 6), q.dtype),
            ShapedArray((q.shape[0], 6, 6), q.dtype),
            ShapedArray((q.shape[0], 6), q.dtype),
        )
    )
    _register_model_ffi(centroidal_map_state_jvp_p, "articulus.centroidal_map_state_jvp")

    centroidal_map_state_val_jvp_p = jcore.Primitive("articulus_centroidal_map_state_val_jvp")
    centroidal_map_state_val_jvp_p.multiple_results = True
    centroidal_map_state_val_jvp_p.def_abstract_eval(
        lambda q, v, dq, dv, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv, 6), q.dtype),
            ShapedArray((q.shape[0], 6, 6), q.dtype),
            ShapedArray((q.shape[0], 6), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv, 6), q.dtype),
            ShapedArray((q.shape[0], 6, 6), q.dtype),
            ShapedArray((q.shape[0], 6), q.dtype),
        )
    )
    _register_model_ffi(
        centroidal_map_state_val_jvp_p,
        "articulus.centroidal_map_state_val_jvp",
        register_batcher=False,
    )
    _register_kin_val_jvp_rules(
        centroidal_map_state_val_jvp_p,
        centroidal_map_state_p,
        centroidal_map_state_jvp_p,
        n_primals=2,
        n_primal_outs=3,
    )

    def _cmap_state_jvp(primals, tangents, *, model_ref, threads):
        qv, qc, v = primals
        _dqv, dqc, dv = tangents
        if _is_zero(dqc) and _is_zero(dv):
            A, I, h = centroidal_map_state_p.bind(qv, qc, v, model_ref=model_ref, threads=threads)
            return (A, I, h), (_zero_like(A), _zero_like(I), _zero_like(h))
        if _can_fuse_kin((dqc, dv)):
            A, I, h, dA, dI, dh = centroidal_map_state_val_jvp_p.bind(
                qv, v, _mat_t(dqc, qc), _mat_t(dv, v), model_ref=model_ref, threads=threads
            )
            return (A, I, h), (dA, dI, dh)
        A, I, h = centroidal_map_state_p.bind(qv, qc, v, model_ref=model_ref, threads=threads)
        dA, dI, dh = centroidal_map_state_jvp_p.bind(
            qv, v, _mat_t(dqc, qc), _mat_t(dv, v), model_ref=model_ref, threads=threads
        )
        return (A, I, h), (dA, dI, dh)

    def _cmap_state_transpose(cts, q, v, dq, dv, *, model_ref, threads):
        A_bar, I_bar, h_bar = cts
        if _is_zero(A_bar) and _is_zero(I_bar) and _is_zero(h_bar):
            return (
                None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
            )
        dt = q.dtype
        q_bar = None
        v_bar = None
        if not (_is_zero(A_bar) and _is_zero(I_bar)):
            q_bar = centroidal_map_vjp_p.bind(
                q,
                _empty(dt) if _is_zero(A_bar) else A_bar,
                _empty(dt) if _is_zero(I_bar) else I_bar,
                model_ref=model_ref,
                threads=threads,
            )
        if not _is_zero(h_bar):
            qb_h, v_bar = centroidal_momentum_vjp_p.bind(
                q, v, h_bar, model_ref=model_ref, threads=threads
            )
            q_bar = qb_h if q_bar is None else q_bar + qb_h
        return (
            None, None,
            (ad.Zero(dq.aval) if q_bar is None else q_bar) if ad.is_undefined_primal(dq) else None,
            (ad.Zero(dv.aval) if v_bar is None else v_bar) if ad.is_undefined_primal(dv) else None,
        )

    ad.primitive_jvps[centroidal_map_state_p] = _cmap_state_jvp
    ad.primitive_transposes[centroidal_map_state_jvp_p] = _cmap_state_transpose

    # ==========================================================================================
    # 6. MULTI-TANGENT DYNAMICS JVP GROUPS (rnea, aba, step) — accelerates jacfwd!
    # ==========================================================================================

    rnea_jvp_group_p = jcore.Primitive("articulus_rnea_jvp_group")
    rnea_jvp_group_p.def_abstract_eval(
        lambda q, v, a, ext, kept, dq, dv, da, dext, *, model_ref, threads, group_count: ShapedArray(
            (dq.shape[0], model_ref.nv), q.dtype
        )
    )
    _register_model_ffi(
        rnea_jvp_group_p,
        "articulus.rnea_jvp_group",
        drop_indices=(4,),
        opt_indices=(3, 8),
        extra_attr_fn=lambda e: {"group_count": int(e["group_count"])},
        register_batcher=False,
    )
    batching.primitive_batchers[rnea_jvp_group_p] = _make_jvp_group_batcher(
        rnea_jvp_group_p, rnea_jvp_group_p, num_primals=5, opt_indices=(3, 8), self_grouped=True
    )
    batching.primitive_batchers[rnea_jvp_p] = _make_jvp_group_batcher(
        rnea_jvp_p, rnea_jvp_group_p, num_primals=5, opt_indices=(3, 8), self_grouped=False
    )

    aba_jvp_group_p = jcore.Primitive("articulus_aba_jvp_group")
    aba_jvp_group_p.def_abstract_eval(
        lambda q, v, tau, ext, kept, dq, dv, dtau, dext, *, model_ref, threads, group_count: ShapedArray(
            (dq.shape[0], model_ref.nv), q.dtype
        )
    )
    _register_model_ffi(
        aba_jvp_group_p,
        "articulus.aba_jvp_group",
        drop_indices=(4,),
        opt_indices=(3, 8),
        extra_attr_fn=lambda e: {"group_count": int(e["group_count"])},
        register_batcher=False,
    )
    batching.primitive_batchers[aba_jvp_group_p] = _make_jvp_group_batcher(
        aba_jvp_group_p, aba_jvp_group_p, num_primals=5, opt_indices=(3, 8), self_grouped=True
    )
    batching.primitive_batchers[aba_jvp_p] = _make_jvp_group_batcher(
        aba_jvp_p, aba_jvp_group_p, num_primals=5, opt_indices=(3, 8), self_grouped=False
    )

    step_jvp_group_p = jcore.Primitive("articulus_step_jvp_group")
    step_jvp_group_p.multiple_results = True
    step_jvp_group_p.def_abstract_eval(
        lambda q, v, tau, ext, vn, kept, dq, dv, dtau, dext, *, model_ref, threads, dt, group_count: (
            ShapedArray((dq.shape[0], model_ref.nv), q.dtype),
            ShapedArray((dq.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(
        step_jvp_group_p,
        "articulus.step_jvp_group",
        drop_indices=(4, 5),
        opt_indices=(3, 9),
        extra_attr_fn=lambda e: {"dt": float(e["dt"]), "group_count": int(e["group_count"])},
        register_batcher=False,
    )
    batching.primitive_batchers[step_jvp_group_p] = _make_jvp_group_batcher(
        step_jvp_group_p, step_jvp_group_p, num_primals=6, opt_indices=(3, 9), self_grouped=True
    )
    batching.primitive_batchers[step_jvp_p] = _make_jvp_group_batcher(
        step_jvp_p, step_jvp_group_p, num_primals=6, opt_indices=(3, 9), self_grouped=False
    )
