"""JAX Primitive definitions for Phase 3: contacts, constrained dynamics, regressors,
and functional per-robot parameter overrides & analytical parameter derivatives."""

from __future__ import annotations

from functools import partial
from typing import Any

from ._ffi import ContactRef, ModelRef, _require_jax, ffi_lower

# ---- Lean contact primitives ---------------------------------------------------------------
contact_acceleration_p: Any = None
contact_acceleration_jvp_p: Any = None
contact_acceleration_val_jvp_p: Any = None
contact_acceleration_vjp_p: Any = None

contact_jt_mv_p: Any = None
contact_jt_mv_jvp_p: Any = None
contact_jt_mv_val_jvp_p: Any = None
contact_jt_mv_vjp_p: Any = None

constrained_aba_p: Any = None
constrained_aba_jvp_p: Any = None
constrained_aba_vjp_p: Any = None

impulse_dynamics_p: Any = None
impulse_dynamics_jvp_p: Any = None
impulse_dynamics_val_jvp_p: Any = None
impulse_dynamics_vjp_p: Any = None
impulse_dynamics_keep_p: Any = None
impulse_dynamics_vjp_kept_p: Any = None

constrained_step_p: Any = None
constrained_step_jvp_p: Any = None
constrained_step_val_jvp_p: Any = None
constrained_step_vjp_p: Any = None
constrained_step_keep_p: Any = None
constrained_step_vjp_kept_p: Any = None

# ---- Regressor primitives ------------------------------------------------------------------
joint_torque_regressor_p: Any = None
rnea_gravity_jacobian_p: Any = None
rnea_joint_dynamics_jacobian_p: Any = None

# ---- Parameterized dynamics & contact primitives -------------------------------------------
pack_model_params_p: Any = None
param_contact_jt_mv_p: Any = None
param_contact_jt_mv_jvp_p: Any = None
param_contact_jt_mv_val_jvp_p: Any = None
param_contact_jt_mv_vjp_p: Any = None

param_rnea_p: Any = None
param_rnea_jvp_p: Any = None
param_rnea_val_jvp_p: Any = None
param_rnea_vjp_p: Any = None

param_aba_p: Any = None
param_aba_jvp_p: Any = None
param_aba_val_jvp_p: Any = None
param_aba_vjp_p: Any = None

param_step_p: Any = None
param_step_jvp_p: Any = None
param_step_val_jvp_p: Any = None
param_step_vjp_p: Any = None

param_constrained_aba_p: Any = None
param_constrained_aba_jvp_p: Any = None
param_constrained_aba_val_jvp_p: Any = None
param_constrained_aba_vjp_p: Any = None

param_impulse_dynamics_p: Any = None
param_impulse_dynamics_jvp_p: Any = None
param_impulse_dynamics_val_jvp_p: Any = None
param_impulse_dynamics_vjp_p: Any = None

param_constrained_step_p: Any = None
param_constrained_step_jvp_p: Any = None
param_constrained_step_val_jvp_p: Any = None
param_constrained_step_vjp_p: Any = None


def register_contacts_primitives(*, forward_velocities_p: Any, make_step_carrier_fn: Any) -> None:
    """Register all Phase 3 JAX primitives."""
    global contact_acceleration_p, contact_acceleration_jvp_p, contact_acceleration_val_jvp_p, contact_acceleration_vjp_p
    global contact_jt_mv_p, contact_jt_mv_jvp_p, contact_jt_mv_val_jvp_p, contact_jt_mv_vjp_p
    global constrained_aba_p, constrained_aba_jvp_p, constrained_aba_vjp_p
    global impulse_dynamics_p, impulse_dynamics_jvp_p, impulse_dynamics_val_jvp_p, impulse_dynamics_vjp_p, impulse_dynamics_keep_p, impulse_dynamics_vjp_kept_p
    global constrained_step_p, constrained_step_jvp_p, constrained_step_val_jvp_p, constrained_step_vjp_p, constrained_step_keep_p, constrained_step_vjp_kept_p
    global joint_torque_regressor_p, rnea_gravity_jacobian_p, rnea_joint_dynamics_jacobian_p
    global pack_model_params_p
    global param_contact_jt_mv_p, param_contact_jt_mv_jvp_p, param_contact_jt_mv_val_jvp_p, param_contact_jt_mv_vjp_p
    global param_rnea_p, param_rnea_jvp_p, param_rnea_val_jvp_p, param_rnea_vjp_p
    global param_aba_p, param_aba_jvp_p, param_aba_val_jvp_p, param_aba_vjp_p
    global param_step_p, param_step_jvp_p, param_step_val_jvp_p, param_step_vjp_p
    global param_constrained_aba_p, param_constrained_aba_jvp_p, param_constrained_aba_val_jvp_p, param_constrained_aba_vjp_p
    global param_impulse_dynamics_p, param_impulse_dynamics_jvp_p, param_impulse_dynamics_val_jvp_p, param_impulse_dynamics_vjp_p
    global param_constrained_step_p, param_constrained_step_jvp_p, param_constrained_step_val_jvp_p, param_constrained_step_vjp_p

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

    def _empty(dtype):
        return jnp.zeros((0,), dtype=dtype)

    def _empty_aval(dtype):
        return ShapedArray((0,), dtype)

    def _is_empty(x) -> bool:
        return x.shape == (0,)

    def _mat_tan(t, primal):
        if _is_zero(t):
            return jnp.zeros(primal.shape, dtype=primal.dtype)
        return t

    def _mat_opt_tan(t, primal):
        if _is_empty(primal) or _is_zero(t):
            return _empty(primal.dtype)
        return t

    def _mat_ct(ct, aval):
        if _is_zero(ct):
            return jnp.zeros(aval.shape, dtype=aval.dtype)
        return ct

    def _mat_opt_ct(ct, dtype):
        if _is_zero(ct):
            return _empty(dtype)
        return ct

    def _param_shapes(B: int, ref: ModelRef):
        nb, nv = ref.num_bodies, ref.nv
        return (
            (B, nb),       # 0: mass
            (B, nb, 3),    # 1: com
            (B, nb, 6),    # 2: inertia_com
            (B, nb, 10),   # 3: inertial_params
            (B, nb, 6),    # 4: placements
            (B, nb, 3),    # 5: translations
            (B, 3),        # 6: gravity
            (B, nv),       # 7: armature
            (B, nv),       # 8: damping
            (B, nv),       # 9: friction
        )

    def _register_zero_jvp(prim):
        def _zero_jvp(primals, tangents, **params):
            out = prim.bind(*primals, **params)
            if prim.multiple_results:
                return out, tuple(_zero_like(o) for o in out)
            return out, _zero_like(out)

        ad.primitive_jvps[prim] = _zero_jvp

    def _make_batcher(prim, *, carrier_out_indices: tuple[int, ...] = ()):
        """Batcher supporting empty (0,) sentinels on both inputs and outputs."""

        def _batch(vector_arg_values, batch_axes, **params):
            vmap_size = None
            for val, bdim in zip(vector_arg_values, batch_axes):
                if bdim is not None:
                    vmap_size = val.shape[bdim]
                    break
            assert vmap_size is not None

            # Determine inner batch size B from first non-empty input
            inner_B = None
            for val, bdim in zip(vector_arg_values, batch_axes):
                if _is_empty(val):
                    continue
                if bdim is None:
                    inner_B = val.shape[0]
                    break
                moved = jnp.moveaxis(val, bdim, 0)
                inner_B = moved.shape[1]
                break
            assert inner_B is not None

            flat_args = []
            for val, bdim in zip(vector_arg_values, batch_axes):
                if _is_empty(val):
                    flat_args.append(val)
                elif bdim is None:
                    bcast = jnp.broadcast_to(val[None, ...], (vmap_size, *val.shape))
                    flat_args.append(bcast.reshape((vmap_size * inner_B, *val.shape[1:])))
                else:
                    moved = jnp.moveaxis(val, bdim, 0)
                    flat_args.append(moved.reshape((vmap_size * inner_B, *moved.shape[2:])))

            out = prim.bind(*flat_args, **params)
            if prim.multiple_results:
                unflat = []
                out_dims = []
                for o in out:
                    if _is_empty(o):
                        unflat.append(o)
                        out_dims.append(None)
                    else:
                        unflat.append(o.reshape((vmap_size, inner_B, *o.shape[1:])))
                        out_dims.append(0)
                return tuple(unflat), tuple(out_dims)
            if _is_empty(out):
                return out, None
            return out.reshape((vmap_size, inner_B, *out.shape[1:])), 0

        return _batch

    def _make_jvp_group_batcher(prim, *, n_primals: int):
        """Batcher for JVP primitives with `group_count` supporting:
        - jacfwd (unbatched primals, batched tangents) -> multi-tangent `TangentGroup`!
        - standard vmap / outer vmap over grouped JVP!
        """

        def _batch(vector_arg_values, batch_axes, **params):
            group_count = params.get("group_count", 1)
            p_vals = vector_arg_values[:n_primals]
            p_axes = batch_axes[:n_primals]
            t_vals = vector_arg_values[n_primals:]
            t_axes = batch_axes[n_primals:]

            vmap_size = None
            for val, bdim in zip(vector_arg_values, batch_axes):
                if bdim is not None:
                    vmap_size = val.shape[bdim]
                    break
            assert vmap_size is not None

            all_primals_unbatched = all(b is None for b in p_axes)
            any_tangent_batched = any(b is not None for b in t_axes)

            if all_primals_unbatched and any_tangent_batched:
                B = p_vals[0].shape[0]
                K = vmap_size
                new_group = group_count * K
                new_t = []
                for val, bdim in zip(t_vals, t_axes):
                    if _is_empty(val):
                        new_t.append(val)
                        continue
                    if bdim is None:
                        # (B * g, *tail) -> (B, g, *tail) -> broadcast K -> (B, K, g, *tail) -> (B * K * g, *tail)
                        tail = val.shape[1:]
                        reshaped = val.reshape((B, group_count, *tail))
                        bcast = jnp.broadcast_to(reshaped[:, None, ...], (B, K, group_count, *tail))
                        new_t.append(bcast.reshape((B * new_group, *tail)))
                    else:
                        # moved: (K, B * g, *tail) -> (K, B, g, *tail) -> (B, K, g, *tail) -> (B * K * g, *tail)
                        moved = jnp.moveaxis(val, bdim, 0)
                        tail = moved.shape[2:]
                        reshaped = moved.reshape((K, B, group_count, *tail))
                        trans = jnp.swapaxes(reshaped, 0, 1)
                        new_t.append(trans.reshape((B * new_group, *tail)))
                new_params = dict(params)
                new_params["group_count"] = new_group
                out = prim.bind(*p_vals, *new_t, **new_params)

                def _unshape(o):
                    tail = o.shape[1:]
                    # (B * K * g, *tail) -> (B, K, g, *tail) -> (K, B, g, *tail) -> (K, B * g, *tail)
                    r = o.reshape((B, K, group_count, *tail))
                    return jnp.swapaxes(r, 0, 1).reshape((K, B * group_count, *tail))

                if prim.multiple_results:
                    return tuple(_unshape(o) for o in out), tuple(0 for _ in out)
                return _unshape(out), 0

            # Outer vmap (at least one primal is batched)
            inner_B = None
            for val, bdim in zip(p_vals, p_axes):
                if _is_empty(val):
                    continue
                if bdim is None:
                    inner_B = val.shape[0]
                    break
                inner_B = jnp.moveaxis(val, bdim, 0).shape[1]
                break
            assert inner_B is not None

            flat_p = []
            for val, bdim in zip(p_vals, p_axes):
                if _is_empty(val):
                    flat_p.append(val)
                elif bdim is None:
                    bcast = jnp.broadcast_to(val[None, ...], (vmap_size, *val.shape))
                    flat_p.append(bcast.reshape((vmap_size * inner_B, *val.shape[1:])))
                else:
                    moved = jnp.moveaxis(val, bdim, 0)
                    flat_p.append(moved.reshape((vmap_size * inner_B, *moved.shape[2:])))

            flat_t = []
            for val, bdim in zip(t_vals, t_axes):
                if _is_empty(val):
                    flat_t.append(val)
                elif bdim is None:
                    bcast = jnp.broadcast_to(val[None, ...], (vmap_size, *val.shape))
                    flat_t.append(bcast.reshape((vmap_size * inner_B * group_count, *val.shape[1:])))
                else:
                    moved = jnp.moveaxis(val, bdim, 0)
                    flat_t.append(moved.reshape((vmap_size * inner_B * group_count, *moved.shape[2:])))

            out = prim.bind(*flat_p, *flat_t, **params)
            if prim.multiple_results:
                res = tuple(
                    o.reshape((vmap_size, inner_B * group_count, *o.shape[1:])) for o in out
                )
                return res, tuple(0 for _ in out)
            return out.reshape((vmap_size, inner_B * group_count, *out.shape[1:])), 0

        return _batch

    def _register_ffi(
        prim,
        target_base: str,
        *,
        drop_indices: tuple[int, ...] = (),
        has_contacts: bool = False,
        has_settings: bool = False,
        attr_keys: tuple[str, ...] = (),
        jvp_n_primals: int | None = None,
    ):
        prim.def_impl(partial(xla.apply_primitive, prim))
        if jvp_n_primals is not None:
            batching.primitive_batchers[prim] = _make_jvp_group_batcher(prim, n_primals=jvp_n_primals)
        else:
            batching.primitive_batchers[prim] = _make_batcher(prim)

        def _lower(platform: str):
            def _rule(ctx, *operands, model_ref: ModelRef, threads: int, **kw):
                keep = [i for i in range(len(operands)) if i not in drop_indices]
                op_in = tuple(operands[i] for i in keep)
                av_in = tuple(ctx.avals_in[i] for i in keep)
                extra: dict[str, Any] = {}
                if platform == "cpu":
                    extra["threads"] = threads
                for k in attr_keys:
                    extra[k] = kw[k]
                return ffi_lower(
                    target_base,
                    ctx,
                    op_in,
                    platform=platform,
                    model_ref=model_ref,
                    contact_ref=kw["contact_ref"] if has_contacts else None,
                    settings=kw["settings"] if has_settings else None,
                    avals_in=av_in,
                    extra_attrs=extra,
                )

            return _rule

        mlir.register_lowering(prim, _lower("cpu"), platform="cpu")
        mlir.register_lowering(prim, _lower("cuda"), platform="cuda")

    def _register_step_ffi(
        prim,
        target_base: str,
        *,
        drop_indices: tuple[int, ...] = (),
        has_contacts: bool = False,
        has_settings: bool = False,
        attr_keys: tuple[str, ...] = (),
        extra_outputs_after_vn: int = 0,
    ):
        """Lowering for step / constrained_step primitives that also emit a zero qn_car output."""
        prim.def_impl(partial(xla.apply_primitive, prim))
        batching.primitive_batchers[prim] = _make_batcher(prim)

        def _lower(platform: str):
            def _rule(ctx, *operands, model_ref: ModelRef, threads: int, **kw):
                keep = [i for i in range(len(operands)) if i not in drop_indices]
                op_in = tuple(operands[i] for i in keep)
                av_in = tuple(ctx.avals_in[i] for i in keep)
                # Primitive outputs: (qn_val, qn_car, vn, [lam])
                # FFI outputs:       (qn_val, vn, [lam])
                ffi_av_out = (ctx.avals_out[0], *ctx.avals_out[2:])
                extra: dict[str, Any] = {}
                if platform == "cpu":
                    extra["threads"] = threads
                for k in attr_keys:
                    extra[k] = kw[k]
                ffi_res = ffi_lower(
                    target_base,
                    ctx,
                    op_in,
                    platform=platform,
                    model_ref=model_ref,
                    contact_ref=kw["contact_ref"] if has_contacts else None,
                    settings=kw["settings"] if has_settings else None,
                    avals_in=av_in,
                    avals_out=ffi_av_out,
                    extra_attrs=extra,
                )
                qn_val = ffi_res[0]
                qn_car_aval = ctx.avals_out[1]
                # Build carrier of shape (B, nv): Euclidean slices from qn_val, zeros for Lie joints
                car_fn = mlir.lower_fun(
                    make_step_carrier_fn(model_ref),
                    multiple_results=False,
                )
                sub_ctx = ctx.replace(avals_in=[ctx.avals_out[0]], avals_out=[qn_car_aval])
                (qn_car,) = car_fn(sub_ctx, qn_val)
                return (qn_val, qn_car, *ffi_res[1:])

            return _rule

        mlir.register_lowering(prim, _lower("cpu"), platform="cpu")
        mlir.register_lowering(prim, _lower("cuda"), platform="cuda")

    import jax
    from jax._src.core import Var as _CoreVar
    from jax._src.interpreters import partial_eval as _src_pe

    def _can_fuse_jvp(tangents) -> bool:
        for t in tangents:
            if _is_zero(t):
                continue
            cur = t
            while cur is not None:
                if isinstance(cur, pe.JaxprTracer):
                    return False
                cur = getattr(cur, "val", None)
        return True

    # ========================================================================================
    # 1. LEAN CONTACT PRIMITIVES
    # ========================================================================================

    # ---- contact_acceleration --------------------------------------------------------------
    contact_acceleration_p = jcore.Primitive("articulus_contact_acceleration")
    contact_acceleration_p.def_abstract_eval(
        lambda qv, qc, v, a, *, model_ref, contact_ref, threads: ShapedArray(
            (qv.shape[0], contact_ref.force_dimension), qv.dtype
        )
    )
    _register_ffi(
        contact_acceleration_p, "articulus.contact_acceleration", drop_indices=(1,), has_contacts=True
    )

    contact_acceleration_jvp_p = jcore.Primitive("articulus_contact_acceleration_jvp")
    contact_acceleration_jvp_p.def_abstract_eval(
        lambda q, v, a, dq, dv, da, *, model_ref, contact_ref, group_count, threads: ShapedArray(
            (q.shape[0] * group_count, contact_ref.force_dimension), q.dtype
        )
    )
    _register_ffi(
        contact_acceleration_jvp_p,
        "articulus.contact_acceleration_jvp",
        has_contacts=True,
        attr_keys=("group_count",),
        jvp_n_primals=3,
    )

    contact_acceleration_val_jvp_p = jcore.Primitive("articulus_contact_acceleration_val_jvp")
    contact_acceleration_val_jvp_p.multiple_results = True
    contact_acceleration_val_jvp_p.def_abstract_eval(
        lambda q, v, a, dq, dv, da, *, model_ref, contact_ref, group_count, threads: (
            ShapedArray((q.shape[0], contact_ref.force_dimension), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    _register_ffi(
        contact_acceleration_val_jvp_p,
        "articulus.contact_acceleration_val_jvp",
        has_contacts=True,
        attr_keys=("group_count",),
    )

    _cacc_val_jvp_fallback = _make_batcher(contact_acceleration_val_jvp_p)

    def _cacc_val_jvp_batcher(vals, bdims, **params):
        prim_vals, tang_vals = vals[:3], vals[3:]
        prim_bdims, tang_bdims = bdims[:3], bdims[3:]
        if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
            p_params = {k: v for k, v in params.items() if k != "group_count"}
            r = contact_acceleration_p.bind(prim_vals[0], prim_vals[1], prim_vals[1], prim_vals[2], **p_params)
            dr = jax.vmap(
                lambda *ts: contact_acceleration_jvp_p.bind(*prim_vals, *ts, **params),
                in_axes=tang_bdims,
            )(*tang_vals)
            return (r, dr), (None, 0)
        return _cacc_val_jvp_fallback(vals, bdims, **params)

    batching.primitive_batchers[contact_acceleration_val_jvp_p] = _cacc_val_jvp_batcher

    def _cacc_val_jvp_pe_rule(saveable, unks_in, inst_in, eqn):
        if not any(unks_in):
            return eqn, None, [False, False], [False, False], []
        if any(unks_in[:3]):
            res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
            return None, eqn, [True, True], [True, True], res
        prim_ins, tang_ins = list(eqn.invars[:3]), list(eqn.invars[3:])
        r_out, dr_out = eqn.outvars
        p_params = {k: v for k, v in eqn.params.items() if k != "group_count"}
        eqn1 = eqn.replace(
            primitive=contact_acceleration_p,
            invars=[prim_ins[0], prim_ins[1], prim_ins[1], prim_ins[2]],
            outvars=[r_out],
            params=p_params,
        )
        eqn2 = eqn.replace(
            primitive=contact_acceleration_jvp_p,
            invars=[*prim_ins, *tang_ins],
            outvars=[dr_out],
        )
        res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
        return eqn1, eqn2, [False, True], [False, True], res

    _src_pe.partial_eval_jaxpr_custom_rules[contact_acceleration_val_jvp_p] = _cacc_val_jvp_pe_rule

    contact_acceleration_vjp_p = jcore.Primitive("articulus_contact_acceleration_vjp")
    contact_acceleration_vjp_p.multiple_results = True
    contact_acceleration_vjp_p.def_abstract_eval(
        lambda q, v, a, rb, *, model_ref, contact_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_ffi(contact_acceleration_vjp_p, "articulus.contact_acceleration_vjp", has_contacts=True)

    def _cacc_jvp(primals, tangents, *, model_ref, contact_ref, threads):
        qv, qc, v, a = primals
        _dqv, dqc, dv, da = tangents
        if _is_zero(dqc) and _is_zero(dv) and _is_zero(da):
            r = contact_acceleration_p.bind(
                qv, qc, v, a, model_ref=model_ref, contact_ref=contact_ref, threads=threads
            )
            return r, _zero_like(r)
        if _can_fuse_jvp((dqc, dv, da)):
            return contact_acceleration_val_jvp_p.bind(
                qv, v, a, _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(da, a),
                model_ref=model_ref, contact_ref=contact_ref, group_count=1, threads=threads,
            )
        r = contact_acceleration_p.bind(
            qv, qc, v, a, model_ref=model_ref, contact_ref=contact_ref, threads=threads
        )
        dr = contact_acceleration_jvp_p.bind(
            qv, v, a, _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(da, a),
            model_ref=model_ref, contact_ref=contact_ref, group_count=1, threads=threads,
        )
        return r, dr

    def _cacc_transpose(ct, q, v, a, dq, dv, da, *, model_ref, contact_ref, group_count, threads):
        assert group_count == 1
        if _is_zero(ct):
            return (
                None, None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                ad.Zero(da.aval) if ad.is_undefined_primal(da) else None,
            )
        qb, vb, ab = contact_acceleration_vjp_p.bind(
            q, v, a, ct, model_ref=model_ref, contact_ref=contact_ref, threads=threads
        )
        return (
            None, None, None,
            qb if ad.is_undefined_primal(dq) else None,
            vb if ad.is_undefined_primal(dv) else None,
            ab if ad.is_undefined_primal(da) else None,
        )

    ad.primitive_jvps[contact_acceleration_p] = _cacc_jvp
    ad.primitive_transposes[contact_acceleration_jvp_p] = _cacc_transpose

    # ---- contact_jt_mv ---------------------------------------------------------------------
    contact_jt_mv_p = jcore.Primitive("articulus_contact_jt_mv")
    contact_jt_mv_p.def_abstract_eval(
        lambda qv, qc, f, *, model_ref, contact_ref, threads: ShapedArray(
            (qv.shape[0], model_ref.nv), qv.dtype
        )
    )
    _register_ffi(contact_jt_mv_p, "articulus.contact_jt_mv", drop_indices=(1,), has_contacts=True)

    contact_jt_mv_jvp_p = jcore.Primitive("articulus_contact_jt_mv_jvp")
    contact_jt_mv_jvp_p.def_abstract_eval(
        lambda q, f, dq, df, *, model_ref, contact_ref, group_count, threads: ShapedArray(
            (q.shape[0] * group_count, model_ref.nv), q.dtype
        )
    )
    _register_ffi(
        contact_jt_mv_jvp_p,
        "articulus.contact_jt_mv_jvp",
        has_contacts=True,
        attr_keys=("group_count",),
        jvp_n_primals=2,
    )

    contact_jt_mv_val_jvp_p = jcore.Primitive("articulus_contact_jt_mv_val_jvp")
    contact_jt_mv_val_jvp_p.multiple_results = True
    contact_jt_mv_val_jvp_p.def_abstract_eval(
        lambda q, f, dq, df, *, model_ref, contact_ref, group_count, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
        )
    )
    _register_ffi(
        contact_jt_mv_val_jvp_p,
        "articulus.contact_jt_mv_val_jvp",
        has_contacts=True,
        attr_keys=("group_count",),
    )

    _cjt_val_jvp_fallback = _make_batcher(contact_jt_mv_val_jvp_p)

    def _cjt_val_jvp_batcher(vals, bdims, **params):
        prim_vals, tang_vals = vals[:2], vals[2:]
        prim_bdims, tang_bdims = bdims[:2], bdims[2:]
        if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
            p_params = {k: v for k, v in params.items() if k != "group_count"}
            y = contact_jt_mv_p.bind(prim_vals[0], prim_vals[0], prim_vals[1], **p_params)
            dy = jax.vmap(
                lambda *ts: contact_jt_mv_jvp_p.bind(*prim_vals, *ts, **params),
                in_axes=tang_bdims,
            )(*tang_vals)
            return (y, dy), (None, 0)
        return _cjt_val_jvp_fallback(vals, bdims, **params)

    batching.primitive_batchers[contact_jt_mv_val_jvp_p] = _cjt_val_jvp_batcher

    def _cjt_val_jvp_pe_rule(saveable, unks_in, inst_in, eqn):
        if not any(unks_in):
            return eqn, None, [False, False], [False, False], []
        if any(unks_in[:2]):
            res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
            return None, eqn, [True, True], [True, True], res
        prim_ins, tang_ins = list(eqn.invars[:2]), list(eqn.invars[2:])
        y_out, dy_out = eqn.outvars
        p_params = {k: v for k, v in eqn.params.items() if k != "group_count"}
        eqn1 = eqn.replace(
            primitive=contact_jt_mv_p,
            invars=[prim_ins[0], prim_ins[0], prim_ins[1]],
            outvars=[y_out],
            params=p_params,
        )
        eqn2 = eqn.replace(
            primitive=contact_jt_mv_jvp_p,
            invars=[*prim_ins, *tang_ins],
            outvars=[dy_out],
        )
        res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
        return eqn1, eqn2, [False, True], [False, True], res

    _src_pe.partial_eval_jaxpr_custom_rules[contact_jt_mv_val_jvp_p] = _cjt_val_jvp_pe_rule

    contact_jt_mv_vjp_p = jcore.Primitive("articulus_contact_jt_mv_vjp")
    contact_jt_mv_vjp_p.multiple_results = True
    contact_jt_mv_vjp_p.def_abstract_eval(
        lambda q, f, yb, *, model_ref, contact_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], contact_ref.force_dimension), q.dtype),
        )
    )
    _register_ffi(contact_jt_mv_vjp_p, "articulus.contact_jt_mv_vjp", has_contacts=True)

    def _cjt_jvp(primals, tangents, *, model_ref, contact_ref, threads):
        qv, qc, f = primals
        _dqv, dqc, df = tangents
        if _is_zero(dqc) and _is_zero(df):
            y = contact_jt_mv_p.bind(
                qv, qc, f, model_ref=model_ref, contact_ref=contact_ref, threads=threads
            )
            return y, _zero_like(y)
        if _can_fuse_jvp((dqc, df)):
            return contact_jt_mv_val_jvp_p.bind(
                qv, f, _mat_tan(dqc, qc), _mat_tan(df, f),
                model_ref=model_ref, contact_ref=contact_ref, group_count=1, threads=threads,
            )
        y = contact_jt_mv_p.bind(
            qv, qc, f, model_ref=model_ref, contact_ref=contact_ref, threads=threads
        )
        dy = contact_jt_mv_jvp_p.bind(
            qv, f, _mat_tan(dqc, qc), _mat_tan(df, f),
            model_ref=model_ref, contact_ref=contact_ref, group_count=1, threads=threads,
        )
        return y, dy

    def _cjt_transpose(ct, q, f, dq, df, *, model_ref, contact_ref, group_count, threads):
        assert group_count == 1
        if _is_zero(ct):
            return (
                None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(df.aval) if ad.is_undefined_primal(df) else None,
            )
        qb, fb = contact_jt_mv_vjp_p.bind(
            q, f, ct, model_ref=model_ref, contact_ref=contact_ref, threads=threads
        )
        return (
            None, None,
            qb if ad.is_undefined_primal(dq) else None,
            fb if ad.is_undefined_primal(df) else None,
        )

    ad.primitive_jvps[contact_jt_mv_p] = _cjt_jvp
    ad.primitive_transposes[contact_jt_mv_jvp_p] = _cjt_transpose

    # ---- constrained_aba -------------------------------------------------------------------
    constrained_aba_p = jcore.Primitive("articulus_constrained_aba")
    constrained_aba_p.multiple_results = True
    constrained_aba_p.def_abstract_eval(
        lambda qv, qc, v, tau, ext, refs, guess, *, model_ref, contact_ref, settings, threads: (
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], contact_ref.force_dimension), qv.dtype),
        )
    )
    _register_ffi(
        constrained_aba_p,
        "articulus.constrained_aba",
        drop_indices=(1,),
        has_contacts=True,
        has_settings=True,
    )

    def _caba_kept_stride(model_ref: ModelRef, contact_ref: ContactRef, settings: Any) -> int:
        if settings[0] == 1:  # Direct
            nv = model_ref.nv
            m = contact_ref.force_dimension
            cnt = contact_ref.size
            return 1 + nv * (nv + 1) // 2 + nv * m + 12 * cnt + m * (m + 1) // 2 + nv
        return model_ref.aba_kept_stride + 1

    constrained_aba_keep_p = jcore.Primitive("articulus_constrained_aba_keep")
    constrained_aba_keep_p.multiple_results = True
    constrained_aba_keep_p.def_abstract_eval(
        lambda qv, qc, v, tau, ext, refs, guess, *, model_ref, contact_ref, settings, threads: (
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], contact_ref.force_dimension), qv.dtype),
            ShapedArray((qv.shape[0], _caba_kept_stride(model_ref, contact_ref, settings)), qv.dtype),
        )
    )
    _register_ffi(
        constrained_aba_keep_p,
        "articulus.constrained_aba_keep",
        drop_indices=(1,),
        has_contacts=True,
        has_settings=True,
    )

    constrained_aba_jvp_p = jcore.Primitive("articulus_constrained_aba_jvp")
    constrained_aba_jvp_p.multiple_results = True
    constrained_aba_jvp_p.def_abstract_eval(
        lambda q, v, tau, ext, refs, guess, a, lam, kept, dq, dv, dtau, dext, *, model_ref, contact_ref, settings, group_count, threads: (
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    _register_ffi(
        constrained_aba_jvp_p,
        "articulus.constrained_aba_jvp",
        drop_indices=(6, 7, 8),
        has_contacts=True,
        has_settings=True,
        attr_keys=("group_count",),
        jvp_n_primals=9,
    )

    constrained_aba_vjp_p = jcore.Primitive("articulus_constrained_aba_vjp")
    constrained_aba_vjp_p.multiple_results = True
    constrained_aba_vjp_p.def_abstract_eval(
        lambda q, v, tau, ext, refs, guess, ab, lb, *, model_ref, contact_ref, settings, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_ffi(
        constrained_aba_vjp_p,
        "articulus.constrained_aba_vjp",
        has_contacts=True,
        has_settings=True,
    )

    constrained_aba_vjp_kept_p = jcore.Primitive("articulus_constrained_aba_vjp_kept")
    constrained_aba_vjp_kept_p.multiple_results = True
    constrained_aba_vjp_kept_p.def_abstract_eval(
        lambda q, v, tau, ext, refs, guess, a, lam, kept, ab, lb, *, model_ref, contact_ref, settings, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_ffi(
        constrained_aba_vjp_kept_p,
        "articulus.constrained_aba_vjp_kept",
        has_contacts=True,
        has_settings=True,
    )
    _caba_vjp_kept_default_batcher = _make_batcher(constrained_aba_vjp_kept_p)
    _caba_vjp_default_batcher = _make_batcher(constrained_aba_vjp_p)

    def _caba_vjp_kept_batcher(vals, bdims, **params):
        if bdims[8] is None:
            return _caba_vjp_default_batcher(vals[:6] + vals[9:], bdims[:6] + bdims[9:], **params)
        return _caba_vjp_kept_default_batcher(vals, bdims, **params)

    batching.primitive_batchers[constrained_aba_vjp_kept_p] = _caba_vjp_kept_batcher

    constrained_aba_val_jvp_p = jcore.Primitive("articulus_constrained_aba_val_jvp")
    constrained_aba_val_jvp_p.multiple_results = True
    constrained_aba_val_jvp_p.def_abstract_eval(
        lambda q, v, tau, ext, refs, guess, dq, dv, dtau, dext, *, model_ref, contact_ref, settings, group_count, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], contact_ref.force_dimension), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    _register_ffi(
        constrained_aba_val_jvp_p,
        "articulus.constrained_aba_val_jvp",
        has_contacts=True,
        has_settings=True,
        attr_keys=("group_count",),
    )

    import jax
    from jax._src.core import Var as _CabaVar
    from jax._src.interpreters import partial_eval as _caba_pe

    _caba_val_jvp_fallback = _make_batcher(constrained_aba_val_jvp_p)

    def _caba_val_jvp_batcher(vals, bdims, **params):
        prim_vals, tang_vals = vals[:6], vals[6:]
        prim_bdims, tang_bdims = bdims[:6], bdims[6:]
        if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
            keep_params = {k: v for k, v in params.items() if k != "group_count"}
            a, lam, kept = constrained_aba_keep_p.bind(
                prim_vals[0], prim_vals[1], *prim_vals[1:], **keep_params
            )
            t_res = jax.vmap(
                lambda *ts: constrained_aba_jvp_p.bind(*prim_vals, a, lam, kept, *ts, **params),
                in_axes=tang_bdims,
            )(*tang_vals)
            return (a, lam, *t_res), (None, None, 0, 0)
        return _caba_val_jvp_fallback(vals, bdims, **params)

    batching.primitive_batchers[constrained_aba_val_jvp_p] = _caba_val_jvp_batcher

    def _caba_val_jvp_pe_rule(saveable, unks_in, inst_in, eqn):
        if not any(unks_in):
            return eqn, None, [False, False, False, False], [False, False, False, False], []
        if any(unks_in[:6]):
            res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CabaVar)]
            return None, eqn, [True, True, True, True], [True, True, True, True], res
        prim_ins, tang_ins = list(eqn.invars[:6]), list(eqn.invars[6:])
        a_out, lam_out, da_out, dlam_out = eqn.outvars
        p = eqn.params
        kept_var = _CabaVar(
            ShapedArray(
                (prim_ins[0].aval.shape[0], _caba_kept_stride(p["model_ref"], p["contact_ref"], p["settings"])),
                prim_ins[0].aval.dtype,
            )
        )
        keep_params = {k: v for k, v in p.items() if k != "group_count"}
        eqn1 = eqn.replace(
            primitive=constrained_aba_keep_p,
            invars=[prim_ins[0], prim_ins[1], *prim_ins[1:]],
            outvars=[a_out, lam_out, kept_var],
            params=keep_params,
        )
        eqn2 = eqn.replace(
            primitive=constrained_aba_jvp_p,
            invars=[*prim_ins, a_out, lam_out, kept_var, *tang_ins],
            outvars=[da_out, dlam_out],
        )
        res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CabaVar)]
        res.extend([a_out, lam_out, kept_var])
        return eqn1, eqn2, [False, False, True, True], [False, False, True, True], res

    _caba_pe.partial_eval_jaxpr_custom_rules[constrained_aba_val_jvp_p] = _caba_val_jvp_pe_rule

    def _can_fuse_caba_jvp(primals, tangents) -> bool:
        for t in tangents:
            if _is_zero(t):
                continue
            cur = t
            while cur is not None:
                if isinstance(cur, pe.JaxprTracer):
                    return False
                cur = getattr(cur, "val", None)
        return True

    def _caba_jvp(primals, tangents, *, model_ref, contact_ref, settings, threads):
        qv, qc, v, tau, ext, refs, guess = primals
        _dqv, dqc, dv, dtau, dext, _drefs, _dguess = tangents
        has_ext = not _is_empty(ext)
        if _is_zero(dqc) and _is_zero(dv) and _is_zero(dtau) and (not has_ext or _is_zero(dext)):
            a, lam = constrained_aba_p.bind(
                qv, qc, v, tau, ext, refs, guess,
                model_ref=model_ref, contact_ref=contact_ref, settings=settings, threads=threads,
            )
            return (a, lam), (_zero_like(a), _zero_like(lam))
        if _can_fuse_caba_jvp((qv, v, tau, ext), (dqc, dv, dtau, dext)):
            a, lam, da, dlam = constrained_aba_val_jvp_p.bind(
                qv, v, tau, ext, refs, guess,
                _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(dtau, tau),
                _mat_tan(dext, ext) if has_ext else _empty(qv.dtype),
                model_ref=model_ref, contact_ref=contact_ref, settings=settings, group_count=1,
                threads=threads,
            )
            return (a, lam), (da, dlam)
        a, lam, kept = constrained_aba_keep_p.bind(
            qv, qc, v, tau, ext, refs, guess,
            model_ref=model_ref, contact_ref=contact_ref, settings=settings, threads=threads,
        )
        da, dlam = constrained_aba_jvp_p.bind(
            qv, v, tau, ext, refs, guess, a, lam, kept,
            _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(dtau, tau),
            _mat_tan(dext, ext) if has_ext else _empty(qv.dtype),
            model_ref=model_ref, contact_ref=contact_ref, settings=settings, group_count=1,
            threads=threads,
        )
        return (a, lam), (da, dlam)

    def _caba_transpose(
        cts, q, v, tau, ext, refs, guess, a, lam, kept, dq, dv, dtau, dext, *,
        model_ref, contact_ref, settings, group_count, threads,
    ):
        assert group_count == 1
        ab, lb = cts
        if _is_zero(ab) and _is_zero(lb):
            return (
                None, None, None, None, None, None, None, None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                ad.Zero(dtau.aval) if ad.is_undefined_primal(dtau) else None,
                ad.Zero(dext.aval) if ad.is_undefined_primal(dext) else None,
            )
        nv_aval = ShapedArray((q.shape[0], model_ref.nv), q.dtype)
        qb, vb, tb = constrained_aba_vjp_kept_p.bind(
            q, v, tau, ext, refs, guess, a, lam, kept,
            _mat_ct(ab, nv_aval), _mat_opt_ct(lb, q.dtype),
            model_ref=model_ref, contact_ref=contact_ref, settings=settings, threads=threads,
        )
        ext_bar = None
        if ad.is_undefined_primal(dext):
            ext_bar = forward_velocities_p.bind(q, tb, model_ref=model_ref, threads=threads)
        return (
            None, None, None, None, None, None, None, None, None,
            qb if ad.is_undefined_primal(dq) else None,
            vb if ad.is_undefined_primal(dv) else None,
            tb if ad.is_undefined_primal(dtau) else None,
            ext_bar,
        )

    ad.primitive_jvps[constrained_aba_p] = _caba_jvp
    ad.primitive_transposes[constrained_aba_jvp_p] = _caba_transpose

    # ---- impulse_dynamics ------------------------------------------------------------------
    impulse_dynamics_p = jcore.Primitive("articulus_impulse_dynamics")
    impulse_dynamics_p.multiple_results = True
    impulse_dynamics_p.def_abstract_eval(
        lambda qv, qc, v, guess, *, model_ref, contact_ref, settings, restitution, threads: (
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], contact_ref.force_dimension), qv.dtype),
        )
    )
    _register_ffi(
        impulse_dynamics_p,
        "articulus.impulse_dynamics",
        drop_indices=(1,),
        has_contacts=True,
        has_settings=True,
        attr_keys=("restitution",),
    )

    def _imp_kept_stride(model_ref: ModelRef, contact_ref: ContactRef, settings: Any) -> int:
        return _caba_kept_stride(model_ref, contact_ref, settings) + model_ref.nv

    impulse_dynamics_keep_p = jcore.Primitive("articulus_impulse_dynamics_keep")
    impulse_dynamics_keep_p.multiple_results = True
    impulse_dynamics_keep_p.def_abstract_eval(
        lambda qv, qc, v, guess, *, model_ref, contact_ref, settings, restitution, threads: (
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], contact_ref.force_dimension), qv.dtype),
            ShapedArray((qv.shape[0], _imp_kept_stride(model_ref, contact_ref, settings)), qv.dtype),
        )
    )
    _register_ffi(
        impulse_dynamics_keep_p,
        "articulus.impulse_dynamics_keep",
        drop_indices=(1,),
        has_contacts=True,
        has_settings=True,
        attr_keys=("restitution",),
    )

    impulse_dynamics_jvp_p = jcore.Primitive("articulus_impulse_dynamics_jvp")
    impulse_dynamics_jvp_p.multiple_results = True
    impulse_dynamics_jvp_p.def_abstract_eval(
        lambda q, v, guess, imp, kept, dq, dv, *, model_ref, contact_ref, settings, restitution, group_count, threads: (
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    _register_ffi(
        impulse_dynamics_jvp_p,
        "articulus.impulse_dynamics_jvp",
        drop_indices=(3, 4),
        has_contacts=True,
        has_settings=True,
        attr_keys=("restitution", "group_count"),
        jvp_n_primals=5,
    )

    impulse_dynamics_vjp_p = jcore.Primitive("articulus_impulse_dynamics_vjp")
    impulse_dynamics_vjp_p.multiple_results = True
    impulse_dynamics_vjp_p.def_abstract_eval(
        lambda q, v, guess, vpb, impb, *, model_ref, contact_ref, settings, restitution, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_ffi(
        impulse_dynamics_vjp_p,
        "articulus.impulse_dynamics_vjp",
        has_contacts=True,
        has_settings=True,
        attr_keys=("restitution",),
    )

    impulse_dynamics_vjp_kept_p = jcore.Primitive("articulus_impulse_dynamics_vjp_kept")
    impulse_dynamics_vjp_kept_p.multiple_results = True
    impulse_dynamics_vjp_kept_p.def_abstract_eval(
        lambda q, v, guess, imp, kept, vpb, impb, *, model_ref, contact_ref, settings, restitution, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_ffi(
        impulse_dynamics_vjp_kept_p,
        "articulus.impulse_dynamics_vjp_kept",
        has_contacts=True,
        has_settings=True,
        attr_keys=("restitution",),
    )
    _imp_vjp_kept_default_batcher = _make_batcher(impulse_dynamics_vjp_kept_p)
    _imp_vjp_default_batcher = _make_batcher(impulse_dynamics_vjp_p)

    def _imp_vjp_kept_batcher(vals, bdims, **params):
        if bdims[4] is None:
            return _imp_vjp_default_batcher(vals[:3] + vals[5:], bdims[:3] + bdims[5:], **params)
        return _imp_vjp_kept_default_batcher(vals, bdims, **params)

    batching.primitive_batchers[impulse_dynamics_vjp_kept_p] = _imp_vjp_kept_batcher

    impulse_dynamics_val_jvp_p = jcore.Primitive("articulus_impulse_dynamics_val_jvp")
    impulse_dynamics_val_jvp_p.multiple_results = True
    impulse_dynamics_val_jvp_p.def_abstract_eval(
        lambda q, v, guess, dq, dv, *, model_ref, contact_ref, settings, restitution, group_count, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], contact_ref.force_dimension), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    _register_ffi(
        impulse_dynamics_val_jvp_p,
        "articulus.impulse_dynamics_val_jvp",
        has_contacts=True,
        has_settings=True,
        attr_keys=("restitution", "group_count"),
    )

    _imp_val_jvp_fallback = _make_batcher(impulse_dynamics_val_jvp_p)

    def _imp_val_jvp_batcher(vals, bdims, **params):
        prim_vals, tang_vals = vals[:3], vals[3:]
        prim_bdims, tang_bdims = bdims[:3], bdims[3:]
        if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
            keep_params = {k: v for k, v in params.items() if k != "group_count"}
            vp, imp, kept = impulse_dynamics_keep_p.bind(
                prim_vals[0], prim_vals[1], *prim_vals[1:], **keep_params
            )
            t_res = jax.vmap(
                lambda *ts: impulse_dynamics_jvp_p.bind(*prim_vals, imp, kept, *ts, **params),
                in_axes=tang_bdims,
            )(*tang_vals)
            return (vp, imp, *t_res), (None, None, 0, 0)
        return _imp_val_jvp_fallback(vals, bdims, **params)

    batching.primitive_batchers[impulse_dynamics_val_jvp_p] = _imp_val_jvp_batcher

    def _imp_val_jvp_pe_rule(saveable, unks_in, inst_in, eqn):
        if not any(unks_in):
            return eqn, None, [False, False, False, False], [False, False, False, False], []
        if any(unks_in[:3]):
            res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
            return None, eqn, [True, True, True, True], [True, True, True, True], res
        prim_ins, tang_ins = list(eqn.invars[:3]), list(eqn.invars[3:])
        vp_out, imp_out, dvp_out, dimp_out = eqn.outvars
        p = eqn.params
        kept_var = _CoreVar(
            ShapedArray(
                (prim_ins[0].aval.shape[0], _imp_kept_stride(p["model_ref"], p["contact_ref"], p["settings"])),
                prim_ins[0].aval.dtype,
            )
        )
        keep_params = {k: v for k, v in p.items() if k != "group_count"}
        eqn1 = eqn.replace(
            primitive=impulse_dynamics_keep_p,
            invars=[prim_ins[0], prim_ins[1], *prim_ins[1:]],
            outvars=[vp_out, imp_out, kept_var],
            params=keep_params,
        )
        eqn2 = eqn.replace(
            primitive=impulse_dynamics_jvp_p,
            invars=[*prim_ins, imp_out, kept_var, *tang_ins],
            outvars=[dvp_out, dimp_out],
        )
        res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
        res.extend([imp_out, kept_var])
        return eqn1, eqn2, [False, False, True, True], [False, False, True, True], res

    _src_pe.partial_eval_jaxpr_custom_rules[impulse_dynamics_val_jvp_p] = _imp_val_jvp_pe_rule

    def _imp_jvp(primals, tangents, *, model_ref, contact_ref, settings, restitution, threads):
        qv, qc, v, guess = primals
        _dqv, dqc, dv, _dg = tangents
        if _is_zero(dqc) and _is_zero(dv):
            vp, imp = impulse_dynamics_p.bind(
                qv, qc, v, guess,
                model_ref=model_ref, contact_ref=contact_ref, settings=settings,
                restitution=restitution, threads=threads,
            )
            return (vp, imp), (_zero_like(vp), _zero_like(imp))
        if _can_fuse_jvp((dqc, dv)):
            vp, imp, dvp, dimp = impulse_dynamics_val_jvp_p.bind(
                qv, v, guess, _mat_tan(dqc, qc), _mat_tan(dv, v),
                model_ref=model_ref, contact_ref=contact_ref, settings=settings,
                restitution=restitution, group_count=1, threads=threads,
            )
            return (vp, imp), (dvp, dimp)
        vp, imp, kept = impulse_dynamics_keep_p.bind(
            qv, qc, v, guess,
            model_ref=model_ref, contact_ref=contact_ref, settings=settings,
            restitution=restitution, threads=threads,
        )
        dvp, dimp = impulse_dynamics_jvp_p.bind(
            qv, v, guess, imp, kept, _mat_tan(dqc, qc), _mat_tan(dv, v),
            model_ref=model_ref, contact_ref=contact_ref, settings=settings,
            restitution=restitution, group_count=1, threads=threads,
        )
        return (vp, imp), (dvp, dimp)

    def _imp_transpose(
        cts, q, v, guess, imp, kept, dq, dv, *,
        model_ref, contact_ref, settings, restitution, group_count, threads,
    ):
        assert group_count == 1
        vpb, impb = cts
        if _is_zero(vpb) and _is_zero(impb):
            return (
                None, None, None, None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
            )
        nv_aval = ShapedArray((q.shape[0], model_ref.nv), q.dtype)
        qb, vb = impulse_dynamics_vjp_kept_p.bind(
            q, v, guess, imp, kept, _mat_ct(vpb, nv_aval), _mat_opt_ct(impb, q.dtype),
            model_ref=model_ref, contact_ref=contact_ref, settings=settings,
            restitution=restitution, threads=threads,
        )
        return (
            None, None, None, None, None,
            qb if ad.is_undefined_primal(dq) else None,
            vb if ad.is_undefined_primal(dv) else None,
        )

    ad.primitive_jvps[impulse_dynamics_p] = _imp_jvp
    ad.primitive_transposes[impulse_dynamics_jvp_p] = _imp_transpose

    # ---- constrained_step ------------------------------------------------------------------
    constrained_step_p = jcore.Primitive("articulus_constrained_step")
    constrained_step_p.multiple_results = True
    constrained_step_p.def_abstract_eval(
        lambda qv, qc, v, tau, ext, refs, guess, *, model_ref, contact_ref, settings, dt, threads: (
            ShapedArray((qv.shape[0], model_ref.nq), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], contact_ref.force_dimension), qv.dtype),
        )
    )
    _register_step_ffi(
        constrained_step_p,
        "articulus.constrained_step",
        drop_indices=(1,),
        has_contacts=True,
        has_settings=True,
        attr_keys=("dt",),
        extra_outputs_after_vn=1,
    )

    constrained_step_keep_p = jcore.Primitive("articulus_constrained_step_keep")
    constrained_step_keep_p.multiple_results = True
    constrained_step_keep_p.def_abstract_eval(
        lambda qv, qc, v, tau, ext, refs, guess, *, model_ref, contact_ref, settings, dt, threads: (
            ShapedArray((qv.shape[0], model_ref.nq), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], contact_ref.force_dimension), qv.dtype),
            ShapedArray((qv.shape[0], _imp_kept_stride(model_ref, contact_ref, settings)), qv.dtype),
        )
    )
    _register_step_ffi(
        constrained_step_keep_p,
        "articulus.constrained_step_keep",
        drop_indices=(1,),
        has_contacts=True,
        has_settings=True,
        attr_keys=("dt",),
        extra_outputs_after_vn=2,
    )

    constrained_step_jvp_p = jcore.Primitive("articulus_constrained_step_jvp")
    constrained_step_jvp_p.multiple_results = True
    # Note: extra residuals `vn, lam, kept` at indices 6, 7, 8 (before tangents) for transpose/VJP!
    constrained_step_jvp_p.def_abstract_eval(
        lambda q, v, tau, ext, refs, guess, vn, lam, kept, dq, dv, dtau, dext, *, model_ref, contact_ref, settings, dt, group_count, threads: (
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    _register_ffi(
        constrained_step_jvp_p,
        "articulus.constrained_step_jvp",
        drop_indices=(6, 7, 8),  # drop `vn, lam, kept` (only needed by transpose)
        has_contacts=True,
        has_settings=True,
        attr_keys=("dt", "group_count"),
        jvp_n_primals=9,
    )

    constrained_step_vjp_p = jcore.Primitive("articulus_constrained_step_vjp")
    constrained_step_vjp_p.multiple_results = True
    constrained_step_vjp_p.def_abstract_eval(
        lambda q, v, tau, ext, refs, guess, vn, qnb, vnb, lb, *, model_ref, contact_ref, settings, dt, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_ffi(
        constrained_step_vjp_p,
        "articulus.constrained_step_vjp",
        has_contacts=True,
        has_settings=True,
        attr_keys=("dt",),
    )

    constrained_step_vjp_kept_p = jcore.Primitive("articulus_constrained_step_vjp_kept")
    constrained_step_vjp_kept_p.multiple_results = True
    constrained_step_vjp_kept_p.def_abstract_eval(
        lambda q, v, tau, ext, refs, guess, vn, lam, kept, qnb, vnb, lb, *, model_ref, contact_ref, settings, dt, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_ffi(
        constrained_step_vjp_kept_p,
        "articulus.constrained_step_vjp_kept",
        has_contacts=True,
        has_settings=True,
        attr_keys=("dt",),
    )
    _cstep_vjp_kept_default_batcher = _make_batcher(constrained_step_vjp_kept_p)
    _cstep_vjp_default_batcher = _make_batcher(constrained_step_vjp_p)

    def _cstep_vjp_kept_batcher(vals, bdims, **params):
        if bdims[8] is None:
            return _cstep_vjp_default_batcher(vals[:7] + vals[9:], bdims[:7] + bdims[9:], **params)
        return _cstep_vjp_kept_default_batcher(vals, bdims, **params)

    batching.primitive_batchers[constrained_step_vjp_kept_p] = _cstep_vjp_kept_batcher

    constrained_step_val_jvp_p = jcore.Primitive("articulus_constrained_step_val_jvp")
    constrained_step_val_jvp_p.multiple_results = True
    constrained_step_val_jvp_p.def_abstract_eval(
        lambda q, v, tau, ext, refs, guess, dq, dv, dtau, dext, *, model_ref, contact_ref, settings, dt, group_count, threads: (
            ShapedArray((q.shape[0], model_ref.nq), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], contact_ref.force_dimension), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    _register_step_ffi(
        constrained_step_val_jvp_p,
        "articulus.constrained_step_val_jvp",
        has_contacts=True,
        has_settings=True,
        attr_keys=("dt", "group_count"),
        extra_outputs_after_vn=4,
    )

    _cstep_val_jvp_fallback = _make_batcher(constrained_step_val_jvp_p)

    def _cstep_val_jvp_batcher(vals, bdims, **params):
        prim_vals, tang_vals = vals[:6], vals[6:]
        prim_bdims, tang_bdims = bdims[:6], bdims[6:]
        if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
            keep_params = {k: v for k, v in params.items() if k != "group_count"}
            qn_val, qn_car, vn, lam, kept = constrained_step_keep_p.bind(
                prim_vals[0], prim_vals[1], *prim_vals[1:], **keep_params
            )
            t_res = jax.vmap(
                lambda *ts: constrained_step_jvp_p.bind(*prim_vals, vn, lam, kept, *ts, **params),
                in_axes=tang_bdims,
            )(*tang_vals)
            return (qn_val, qn_car, vn, lam, *t_res), (None, None, None, None, 0, 0, 0)
        return _cstep_val_jvp_fallback(vals, bdims, **params)

    batching.primitive_batchers[constrained_step_val_jvp_p] = _cstep_val_jvp_batcher

    def _cstep_val_jvp_pe_rule(saveable, unks_in, inst_in, eqn):
        if not any(unks_in):
            return eqn, None, [False] * 7, [False] * 7, []
        if any(unks_in[:6]):
            res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
            return None, eqn, [True] * 7, [True] * 7, res
        prim_ins, tang_ins = list(eqn.invars[:6]), list(eqn.invars[6:])
        qn_val_out, qn_car_out, vn_out, lam_out, dqn_out, dvn_out, dlam_out = eqn.outvars
        p = eqn.params
        kept_var = _CoreVar(
            ShapedArray(
                (prim_ins[0].aval.shape[0], _imp_kept_stride(p["model_ref"], p["contact_ref"], p["settings"])),
                prim_ins[0].aval.dtype,
            )
        )
        keep_params = {k: v for k, v in p.items() if k != "group_count"}
        eqn1 = eqn.replace(
            primitive=constrained_step_keep_p,
            invars=[prim_ins[0], prim_ins[1], *prim_ins[1:]],
            outvars=[qn_val_out, qn_car_out, vn_out, lam_out, kept_var],
            params=keep_params,
        )
        eqn2 = eqn.replace(
            primitive=constrained_step_jvp_p,
            invars=[*prim_ins, vn_out, lam_out, kept_var, *tang_ins],
            outvars=[dqn_out, dvn_out, dlam_out],
        )
        res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
        res.extend([vn_out, lam_out, kept_var])
        return eqn1, eqn2, [False, False, False, False, True, True, True], [False, False, False, False, True, True, True], res

    _src_pe.partial_eval_jaxpr_custom_rules[constrained_step_val_jvp_p] = _cstep_val_jvp_pe_rule

    def _cstep_jvp(primals, tangents, *, model_ref, contact_ref, settings, dt, threads):
        qv, qc, v, tau, ext, refs, guess = primals
        _dqv, dqc, dv, dtau, dext, _drefs, _dguess = tangents
        has_ext = not _is_empty(ext)
        if _is_zero(dqc) and _is_zero(dv) and _is_zero(dtau) and (not has_ext or _is_zero(dext)):
            qn_val, qn_car, vn, lam = constrained_step_p.bind(
                qv, qc, v, tau, ext, refs, guess,
                model_ref=model_ref, contact_ref=contact_ref, settings=settings, dt=dt, threads=threads,
            )
            return (qn_val, qn_car, vn, lam), (
                _zero_like(qn_val), _zero_like(qn_car), _zero_like(vn), _zero_like(lam)
            )
        if _can_fuse_jvp((dqc, dv, dtau, dext)):
            qn_val, qn_car, vn, lam, dqn, dvn, dlam = constrained_step_val_jvp_p.bind(
                qv, v, tau, ext, refs, guess,
                _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(dtau, tau),
                _mat_tan(dext, ext) if has_ext else _empty(qv.dtype),
                model_ref=model_ref, contact_ref=contact_ref, settings=settings, dt=dt, group_count=1,
                threads=threads,
            )
            return (qn_val, qn_car, vn, lam), (_zero_like(qn_val), dqn, dvn, dlam)
        qn_val, qn_car, vn, lam, kept = constrained_step_keep_p.bind(
            qv, qc, v, tau, ext, refs, guess,
            model_ref=model_ref, contact_ref=contact_ref, settings=settings, dt=dt, threads=threads,
        )
        dqn, dvn, dlam = constrained_step_jvp_p.bind(
            qv, v, tau, ext, refs, guess, vn, lam, kept,
            _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(dtau, tau),
            _mat_tan(dext, ext) if has_ext else _empty(qv.dtype),
            model_ref=model_ref, contact_ref=contact_ref, settings=settings, dt=dt, group_count=1,
            threads=threads,
        )
        return (qn_val, qn_car, vn, lam), (_zero_like(qn_val), dqn, dvn, dlam)

    def _cstep_transpose(
        cts, q, v, tau, ext, refs, guess, vn, lam, kept, dq, dv, dtau, dext, *,
        model_ref, contact_ref, settings, dt, group_count, threads,
    ):
        assert group_count == 1
        qnb, vnb, lb = cts
        if _is_zero(qnb) and _is_zero(vnb) and _is_zero(lb):
            return (
                None, None, None, None, None, None, None, None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                ad.Zero(dtau.aval) if ad.is_undefined_primal(dtau) else None,
                ad.Zero(dext.aval) if ad.is_undefined_primal(dext) else None,
            )
        qb, vb, tb = constrained_step_vjp_kept_p.bind(
            q, v, tau, ext, refs, guess, vn, lam, kept,
            _mat_opt_ct(qnb, q.dtype), _mat_opt_ct(vnb, q.dtype), _mat_opt_ct(lb, q.dtype),
            model_ref=model_ref, contact_ref=contact_ref, settings=settings, dt=dt, threads=threads,
        )
        ext_bar = None
        if ad.is_undefined_primal(dext):
            ext_bar = forward_velocities_p.bind(q, tb, model_ref=model_ref, threads=threads)
        return (
            None, None, None, None, None, None, None, None, None,
            qb if ad.is_undefined_primal(dq) else None,
            vb if ad.is_undefined_primal(dv) else None,
            tb if ad.is_undefined_primal(dtau) else None,
            ext_bar,
        )

    ad.primitive_jvps[constrained_step_p] = _cstep_jvp
    ad.primitive_transposes[constrained_step_jvp_p] = _cstep_transpose

    # ========================================================================================
    # 2. REGRESSOR PRIMITIVES
    # ========================================================================================

    joint_torque_regressor_p = jcore.Primitive("articulus_joint_torque_regressor")
    joint_torque_regressor_p.multiple_results = True
    joint_torque_regressor_p.def_abstract_eval(
        lambda q, v, a, ext, *, model_ref, want_placements, want_gravity, want_armature, want_damping, want_friction, threads: (
            ShapedArray((q.shape[0], model_ref.nv, model_ref.num_bodies * 10), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv, model_ref.num_bodies * 6), q.dtype) if want_placements else _empty_aval(q.dtype),
            ShapedArray((q.shape[0], model_ref.nv, 3), q.dtype) if want_gravity else _empty_aval(q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype) if want_armature else _empty_aval(q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype) if want_damping else _empty_aval(q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype) if want_friction else _empty_aval(q.dtype),
        )
    )
    _register_ffi(joint_torque_regressor_p, "articulus.joint_torque_regressor")
    _register_zero_jvp(joint_torque_regressor_p)

    rnea_gravity_jacobian_p = jcore.Primitive("articulus_rnea_gravity_jacobian")
    rnea_gravity_jacobian_p.def_abstract_eval(
        lambda q, *, model_ref, threads: ShapedArray((q.shape[0], model_ref.nv, 3), q.dtype)
    )
    _register_ffi(rnea_gravity_jacobian_p, "articulus.rnea_gravity_jacobian")
    _register_zero_jvp(rnea_gravity_jacobian_p)

    rnea_joint_dynamics_jacobian_p = jcore.Primitive("articulus_rnea_joint_dynamics_jacobian")
    rnea_joint_dynamics_jacobian_p.multiple_results = True
    rnea_joint_dynamics_jacobian_p.def_abstract_eval(
        lambda v, a, *, model_ref, want_armature, want_damping, want_friction, threads: (
            ShapedArray((v.shape[0], model_ref.nv), v.dtype) if want_armature else _empty_aval(v.dtype),
            ShapedArray((v.shape[0], model_ref.nv), v.dtype) if want_damping else _empty_aval(v.dtype),
            ShapedArray((v.shape[0], model_ref.nv), v.dtype) if want_friction else _empty_aval(v.dtype),
        )
    )
    _register_ffi(rnea_joint_dynamics_jacobian_p, "articulus.rnea_joint_dynamics_jacobian")
    _register_zero_jvp(rnea_joint_dynamics_jacobian_p)

    # ========================================================================================
    # 3. PARAMETERIZED DYNAMICS & CONTACT PRIMITIVES
    # ========================================================================================
    # Shared helper for the 10 differentiable parameter inputs:
    #   diff_p = (mass, com, ic6, pi, place_car, trans, grav, arm, damp, fric)
    #   upload_non_diff = (p_mass, p_com, p_ic33, p_pose7, p_fvel)
    # ---- pack_model_params (pure FFI packing for zero-copy per-robot parameters) -----------
    pack_model_params_p = jcore.Primitive("articulus_pack_model_params")
    pack_model_params_p.multiple_results = True

    def _pack_params_abstract(p_mass, p_com, p_ic33, p_pose7, p_trans, *, model_ref, want_ci, want_xtree, want_tol, threads):
        B = p_mass.shape[0] if p_mass.shape != (0,) else (p_pose7.shape[0] if p_pose7.shape != (0,) else p_trans.shape[0])
        dt = p_mass.dtype
        nb = model_ref.num_bodies
        return (
            ShapedArray((B, nb, 10), dt) if want_ci else _empty_aval(dt),
            ShapedArray((B, nb, 12), dt) if want_xtree else _empty_aval(dt),
            ShapedArray((B, nb), dt) if want_tol else _empty_aval(dt),
        )

    pack_model_params_p.def_abstract_eval(_pack_params_abstract)
    _register_ffi(pack_model_params_p, "articulus.pack_model_params")
    _register_zero_jvp(pack_model_params_p)

    # Notice: (grav, arm, damp, fric) serve as BOTH zero-copy primal bind inputs AND diff inputs!
    # The 8 primal FFI bind buffers are:
    #   u8 = (p_ci, p_xtree, p_tol, grav, arm, damp, fric, p_fvel)
    # And the 6 separate differentiable leaves (dropped in FFI lowering) are:
    #   d6 = (mass, com, ic6, pi, place_car, trans)

    def _split_p10_vjp_avals(B: int, dtype, model_ref: ModelRef, grad_mask: int):
        shapes = _param_shapes(B, model_ref)
        return tuple(
            ShapedArray(shapes[i], dtype) if (grad_mask & (1 << i)) else _empty_aval(dtype)
            for i in range(10)
        )

    def _extract_param_tangents(dt_u, dt_d, p_u, p_d):
        """Map (dt_u[0..7], dt_d[0..5]) -> 10 Articulus ParameterTangents (dmass..dfric)."""
        # u8: (p_ci, p_xtree, p_tol, grav, arm, damp, fric, p_fvel)
        # d6: (mass, com, ic6, pi, place_car, trans)
        return (
            _mat_opt_tan(dt_d[0], p_d[0]),  # 0: mass
            _mat_opt_tan(dt_d[1], p_d[1]),  # 1: com
            _mat_opt_tan(dt_d[2], p_d[2]),  # 2: inertia_com
            _mat_opt_tan(dt_d[3], p_d[3]),  # 3: inertial_params
            _mat_opt_tan(dt_d[4], p_d[4]),  # 4: placements
            _mat_opt_tan(dt_d[5], p_d[5]),  # 5: translations
            _mat_opt_tan(dt_u[3], p_u[3]),  # 6: gravity
            _mat_opt_tan(dt_u[4], p_u[4]),  # 7: armature
            _mat_opt_tan(dt_u[5], p_u[5]),  # 8: damping
            _mat_opt_tan(dt_u[6], p_u[6]),  # 9: friction
        )

    def _any_param_tangent_nonzero(dt_u, dt_d, p_u, p_d) -> bool:
        pairs = (
            (dt_d[0], p_d[0]), (dt_d[1], p_d[1]), (dt_d[2], p_d[2]),
            (dt_d[3], p_d[3]), (dt_d[4], p_d[4]), (dt_d[5], p_d[5]),
            (dt_u[3], p_u[3]), (dt_u[4], p_u[4]), (dt_u[5], p_u[5]),
            (dt_u[6], p_u[6]),
        )
        return any((not _is_empty(p)) and (not _is_zero(dt)) for dt, p in pairs)

    def _transpose_param_mask(dp10):
        mask = 0
        for i, t in enumerate(dp10):
            if ad.is_undefined_primal(t):
                mask |= 1 << i
        return mask

    def _transpose_param_returns(dp10, g10):
        return tuple(g10[i] if ad.is_undefined_primal(dp10[i]) else None for i in range(10))

    # ---- param_contact_jt_mv (placements override only) ------------------------------------
    # Primal args (6): (qv, qc, forces, p_xtree, place_car, d_trans) -> FFI drops (1, 4, 5)
    param_contact_jt_mv_p = jcore.Primitive("articulus_param_contact_jt_mv")
    param_contact_jt_mv_p.def_abstract_eval(
        lambda qv, qc, f, p_xtree, pcar, dtr, *, model_ref, contact_ref, param_mask, threads: ShapedArray(
            (qv.shape[0], model_ref.nv), qv.dtype
        )
    )
    _register_ffi(
        param_contact_jt_mv_p,
        "articulus.param_contact_jt_mv",
        drop_indices=(1, 4, 5),
        has_contacts=True,
        attr_keys=("param_mask",),
    )

    # JVP args (7): primals (q, forces, p_xtree) [3] + tangents (dq, df, d_place, d_trans) [4]
    # FFI order (7): (q, forces, dq, df, p_xtree, d_place, d_trans)
    param_contact_jt_mv_jvp_p = jcore.Primitive("articulus_param_contact_jt_mv_jvp")
    param_contact_jt_mv_jvp_p.def_abstract_eval(
        lambda q, f, p_xtree, dq, df, dpl, dtr, *, model_ref, contact_ref, param_mask, group_count, threads: ShapedArray(
            (q.shape[0] * group_count, model_ref.nv), q.dtype
        )
    )
    param_contact_jt_mv_jvp_p.def_impl(partial(xla.apply_primitive, param_contact_jt_mv_jvp_p))
    batching.primitive_batchers[param_contact_jt_mv_jvp_p] = _make_jvp_group_batcher(
        param_contact_jt_mv_jvp_p, n_primals=3
    )

    def _pcjt_jvp_lower(platform: str):
        def _rule(ctx, q, f, p_xtree, dq, df, dpl, dtr, *, model_ref, contact_ref, param_mask, group_count, threads):
            # Reorder to FFI order: (q, f, dq, df, p_xtree, dpl, dtr)
            ops = (q, f, dq, df, p_xtree, dpl, dtr)
            avs = (ctx.avals_in[0], ctx.avals_in[1], ctx.avals_in[3], ctx.avals_in[4],
                   ctx.avals_in[2], ctx.avals_in[5], ctx.avals_in[6])
            extra = {"param_mask": param_mask, "group_count": group_count}
            if platform == "cpu":
                extra["threads"] = threads
            return ffi_lower(
                "articulus.param_contact_jt_mv_jvp", ctx, ops, platform=platform,
                model_ref=model_ref, contact_ref=contact_ref, avals_in=avs, extra_attrs=extra,
            )

        return _rule

    mlir.register_lowering(param_contact_jt_mv_jvp_p, _pcjt_jvp_lower("cpu"), platform="cpu")
    mlir.register_lowering(param_contact_jt_mv_jvp_p, _pcjt_jvp_lower("cuda"), platform="cuda")

    param_contact_jt_mv_val_jvp_p = jcore.Primitive("articulus_param_contact_jt_mv_val_jvp")
    param_contact_jt_mv_val_jvp_p.multiple_results = True
    param_contact_jt_mv_val_jvp_p.def_abstract_eval(
        lambda q, f, p_xtree, dq, df, dpl, dtr, *, model_ref, contact_ref, param_mask, group_count, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
        )
    )
    param_contact_jt_mv_val_jvp_p.def_impl(partial(xla.apply_primitive, param_contact_jt_mv_val_jvp_p))
    _pcjt_val_jvp_fallback = _make_batcher(param_contact_jt_mv_val_jvp_p)

    def _pcjt_val_jvp_batcher(vals, bdims, **params):
        prim_vals, tang_vals = vals[:3], vals[3:]
        prim_bdims, tang_bdims = bdims[:3], bdims[3:]
        if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
            p_params = {k: v for k, v in params.items() if k != "group_count"}
            y = param_contact_jt_mv_p.bind(
                prim_vals[0], prim_vals[0], prim_vals[1], prim_vals[2], prim_vals[2], prim_vals[2], **p_params
            )
            dy = jax.vmap(
                lambda *ts: param_contact_jt_mv_jvp_p.bind(*prim_vals, *ts, **params),
                in_axes=tang_bdims,
            )(*tang_vals)
            return (y, dy), (None, 0)
        return _pcjt_val_jvp_fallback(vals, bdims, **params)

    batching.primitive_batchers[param_contact_jt_mv_val_jvp_p] = _pcjt_val_jvp_batcher

    def _pcjt_val_jvp_lower(platform: str):
        def _rule(ctx, q, f, p_xtree, dq, df, dpl, dtr, *, model_ref, contact_ref, param_mask, group_count, threads):
            ops = (q, f, dq, df, p_xtree, dpl, dtr)
            avs = (ctx.avals_in[0], ctx.avals_in[1], ctx.avals_in[3], ctx.avals_in[4],
                   ctx.avals_in[2], ctx.avals_in[5], ctx.avals_in[6])
            extra = {"param_mask": param_mask, "group_count": group_count}
            if platform == "cpu":
                extra["threads"] = threads
            return ffi_lower(
                "articulus.param_contact_jt_mv_val_jvp", ctx, ops, platform=platform,
                model_ref=model_ref, contact_ref=contact_ref, avals_in=avs, extra_attrs=extra,
            )

        return _rule

    mlir.register_lowering(param_contact_jt_mv_val_jvp_p, _pcjt_val_jvp_lower("cpu"), platform="cpu")
    mlir.register_lowering(param_contact_jt_mv_val_jvp_p, _pcjt_val_jvp_lower("cuda"), platform="cuda")

    def _pcjt_val_jvp_pe_rule(saveable, unks_in, inst_in, eqn):
        if not any(unks_in):
            return eqn, None, [False, False], [False, False], []
        if any(unks_in[:3]):
            res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
            return None, eqn, [True, True], [True, True], res
        prim_ins, tang_ins = list(eqn.invars[:3]), list(eqn.invars[3:])
        y_out, dy_out = eqn.outvars
        p_params = {k: v for k, v in eqn.params.items() if k != "group_count"}
        eqn1 = eqn.replace(
            primitive=param_contact_jt_mv_p,
            invars=[prim_ins[0], prim_ins[0], prim_ins[1], prim_ins[2], prim_ins[2], prim_ins[2]],
            outvars=[y_out],
            params=p_params,
        )
        eqn2 = eqn.replace(
            primitive=param_contact_jt_mv_jvp_p,
            invars=[*prim_ins, *tang_ins],
            outvars=[dy_out],
        )
        res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
        return eqn1, eqn2, [False, True], [False, True], res

    _src_pe.partial_eval_jaxpr_custom_rules[param_contact_jt_mv_val_jvp_p] = _pcjt_val_jvp_pe_rule

    param_contact_jt_mv_vjp_p = jcore.Primitive("articulus_param_contact_jt_mv_vjp")
    param_contact_jt_mv_vjp_p.multiple_results = True
    param_contact_jt_mv_vjp_p.def_abstract_eval(
        lambda q, f, yb, p_xtree, *, model_ref, contact_ref, param_mask, want_place, want_trans, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], contact_ref.force_dimension), q.dtype),
            ShapedArray((q.shape[0], model_ref.num_bodies, 6), q.dtype) if want_place else _empty_aval(q.dtype),
            ShapedArray((q.shape[0], model_ref.num_bodies, 3), q.dtype) if want_trans else _empty_aval(q.dtype),
        )
    )
    _register_ffi(
        param_contact_jt_mv_vjp_p,
        "articulus.param_contact_jt_mv_vjp",
        has_contacts=True,
        attr_keys=("param_mask",),
    )

    def _pcjt_jvp(primals, tangents, *, model_ref, contact_ref, param_mask, threads):
        qv, qc, f, p_xtree, pcar, tr = primals
        _dqv, dqc, df, _dxtree, dpl, dtr = tangents
        if _is_zero(dqc) and _is_zero(df) and (_is_empty(pcar) or _is_zero(dpl)) and (_is_empty(tr) or _is_zero(dtr)):
            y = param_contact_jt_mv_p.bind(
                qv, qc, f, p_xtree, pcar, tr,
                model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask, threads=threads,
            )
            return y, _zero_like(y)
        if _can_fuse_jvp((dqc, df, dpl, dtr)):
            return param_contact_jt_mv_val_jvp_p.bind(
                qv, f, p_xtree,
                _mat_tan(dqc, qc), _mat_tan(df, f), _mat_opt_tan(dpl, pcar), _mat_opt_tan(dtr, tr),
                model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask, group_count=1,
                threads=threads,
            )
        y = param_contact_jt_mv_p.bind(
            qv, qc, f, p_xtree, pcar, tr,
            model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask, threads=threads,
        )
        dy = param_contact_jt_mv_jvp_p.bind(
            qv, f, p_xtree,
            _mat_tan(dqc, qc), _mat_tan(df, f), _mat_opt_tan(dpl, pcar), _mat_opt_tan(dtr, tr),
            model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask, group_count=1,
            threads=threads,
        )
        return y, dy

    def _pcjt_transpose(ct, q, f, p_xtree, dq, df, dpl, dtr, *, model_ref, contact_ref, param_mask, group_count, threads):
        assert group_count == 1
        if _is_zero(ct):
            return (
                None, None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(df.aval) if ad.is_undefined_primal(df) else None,
                ad.Zero(dpl.aval) if ad.is_undefined_primal(dpl) else None,
                ad.Zero(dtr.aval) if ad.is_undefined_primal(dtr) else None,
            )
        want_pl = ad.is_undefined_primal(dpl)
        want_tr = ad.is_undefined_primal(dtr)
        qb, fb, gpl, gtr = param_contact_jt_mv_vjp_p.bind(
            q, f, ct, p_xtree,
            model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
            want_place=want_pl, want_trans=want_tr, threads=threads,
        )
        return (
            None, None, None,
            qb if ad.is_undefined_primal(dq) else None,
            fb if ad.is_undefined_primal(df) else None,
            gpl if want_pl else None,
            gtr if want_tr else None,
        )

    ad.primitive_jvps[param_contact_jt_mv_p] = _pcjt_jvp
    ad.primitive_transposes[param_contact_jt_mv_jvp_p] = _pcjt_transpose

    # ---- Factory for param_rnea / param_aba (same 4-state + 8-packed-param shape!) ---------
    def _make_param_dyn_family(op_name: str, negate_ext_bar: bool):
        # Primal args (19): (qv, qc, v, x, ext, u8[0..7], d6[0..5])
        #   FFI drops qc (1) and d6[0..5] (13..18) -> 12 FFI args!
        p_primal = jcore.Primitive(f"articulus_param_{op_name}")
        p_primal.def_abstract_eval(
            lambda qv, *rest, model_ref, param_mask, threads: ShapedArray(
                (qv.shape[0], model_ref.nv), qv.dtype
            )
        )
        _register_ffi(
            p_primal,
            f"articulus.param_{op_name}",
            drop_indices=(1, 13, 14, 15, 16, 17, 18),
            attr_keys=("param_mask",),
        )

        # JVP args (26): primals (q, v, x, ext, u8[0..7]) [12] + tangents (dq, dv, dx, dext, dp[0..9]) [14]
        # FFI order: (q, v, x, ext, dq, dv, dx, dext, u8[0..7], dp[0..9])
        p_jvp = jcore.Primitive(f"articulus_param_{op_name}_jvp")
        p_jvp.def_abstract_eval(
            lambda q, *rest, model_ref, param_mask, group_count, threads: ShapedArray(
                (q.shape[0] * group_count, model_ref.nv), q.dtype
            )
        )
        p_jvp.def_impl(partial(xla.apply_primitive, p_jvp))
        batching.primitive_batchers[p_jvp] = _make_jvp_group_batcher(p_jvp, n_primals=12)

        def _jvp_lower(platform: str):
            def _rule(ctx, *ops, model_ref, param_mask, group_count, threads):
                # ops: [0..3]=state, [4..11]=u8, [12..15]=dstate, [16..25]=dp10
                perm = (0, 1, 2, 3, 12, 13, 14, 15, *range(4, 12), *range(16, 26))
                reord = tuple(ops[i] for i in perm)
                av_reord = tuple(ctx.avals_in[i] for i in perm)
                extra = {"param_mask": param_mask, "group_count": group_count}
                if platform == "cpu":
                    extra["threads"] = threads
                return ffi_lower(
                    f"articulus.param_{op_name}_jvp", ctx, reord, platform=platform,
                    model_ref=model_ref, avals_in=av_reord, extra_attrs=extra,
                )

            return _rule

        mlir.register_lowering(p_jvp, _jvp_lower("cpu"), platform="cpu")
        mlir.register_lowering(p_jvp, _jvp_lower("cuda"), platform="cuda")

        p_val_jvp = jcore.Primitive(f"articulus_param_{op_name}_val_jvp")
        p_val_jvp.multiple_results = True
        p_val_jvp.def_abstract_eval(
            lambda q, *rest, model_ref, param_mask, group_count, threads: (
                ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            )
        )
        p_val_jvp.def_impl(partial(xla.apply_primitive, p_val_jvp))
        _val_jvp_fallback = _make_batcher(p_val_jvp)

        def _val_jvp_batcher(vals, bdims, **params):
            prim_vals, tang_vals = vals[:12], vals[12:]
            prim_bdims, tang_bdims = bdims[:12], bdims[12:]
            if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
                p_params = {k: v for k, v in params.items() if k != "group_count"}
                y = p_primal.bind(
                    prim_vals[0], prim_vals[1], *prim_vals[1:], *(prim_vals[0],) * 6, **p_params
                )
                dy = jax.vmap(
                    lambda *ts: p_jvp.bind(*prim_vals, *ts, **params),
                    in_axes=tang_bdims,
                )(*tang_vals)
                return (y, dy), (None, 0)
            return _val_jvp_fallback(vals, bdims, **params)

        batching.primitive_batchers[p_val_jvp] = _val_jvp_batcher

        def _val_jvp_lower(platform: str):
            def _rule(ctx, *ops, model_ref, param_mask, group_count, threads):
                perm = (0, 1, 2, 3, 12, 13, 14, 15, *range(4, 12), *range(16, 26))
                reord = tuple(ops[i] for i in perm)
                av_reord = tuple(ctx.avals_in[i] for i in perm)
                extra = {"param_mask": param_mask, "group_count": group_count}
                if platform == "cpu":
                    extra["threads"] = threads
                return ffi_lower(
                    f"articulus.param_{op_name}_val_jvp", ctx, reord, platform=platform,
                    model_ref=model_ref, avals_in=av_reord, extra_attrs=extra,
                )

            return _rule

        mlir.register_lowering(p_val_jvp, _val_jvp_lower("cpu"), platform="cpu")
        mlir.register_lowering(p_val_jvp, _val_jvp_lower("cuda"), platform="cuda")

        def _val_jvp_pe_rule(saveable, unks_in, inst_in, eqn):
            if not any(unks_in):
                return eqn, None, [False, False], [False, False], []
            if any(unks_in[:12]):
                res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
                return None, eqn, [True, True], [True, True], res
            prim_ins, tang_ins = list(eqn.invars[:12]), list(eqn.invars[12:])
            y_out, dy_out = eqn.outvars
            p_params = {k: v for k, v in eqn.params.items() if k != "group_count"}
            eqn1 = eqn.replace(
                primitive=p_primal,
                invars=[prim_ins[0], prim_ins[1], *prim_ins[1:], *(prim_ins[0],) * 6],
                outvars=[y_out],
                params=p_params,
            )
            eqn2 = eqn.replace(
                primitive=p_jvp,
                invars=[*prim_ins, *tang_ins],
                outvars=[dy_out],
            )
            res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
            return eqn1, eqn2, [False, True], [False, True], res

        _src_pe.partial_eval_jaxpr_custom_rules[p_val_jvp] = _val_jvp_pe_rule

        # VJP args (13): (q, v, x, ext, ct, u8[0..7]) -> 14 outputs (qb, vb, xb, ext_bar, g[0..9])
        p_vjp = jcore.Primitive(f"articulus_param_{op_name}_vjp")
        p_vjp.multiple_results = True
        p_vjp.def_abstract_eval(
            lambda q, *rest, model_ref, param_mask, grad_mask, want_ext_bar, threads: (
                ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                ShapedArray((q.shape[0], model_ref.num_bodies, 6), q.dtype) if want_ext_bar else _empty_aval(q.dtype),
                *_split_p10_vjp_avals(q.shape[0], q.dtype, model_ref, grad_mask),
            )
        )
        _register_ffi(p_vjp, f"articulus.param_{op_name}_vjp", attr_keys=("param_mask",))

        def _jvp_rule(primals, tangents, *, model_ref, param_mask, threads):
            qv, qc, v, x, ext = primals[:5]
            u8 = primals[5:13]
            d6 = primals[13:19]
            _dqv, dqc, dv, dx, dext = tangents[:5]
            dt_u8 = tangents[5:13]
            dt_d6 = tangents[13:19]
            has_ext = not _is_empty(ext)
            any_state = (not _is_zero(dqc)) or (not _is_zero(dv)) or (not _is_zero(dx)) or (has_ext and not _is_zero(dext))
            any_param = _any_param_tangent_nonzero(dt_u8, dt_d6, u8, d6)
            if not any_state and not any_param:
                y = p_primal.bind(*primals, model_ref=model_ref, param_mask=param_mask, threads=threads)
                return y, _zero_like(y)
            dp10 = _extract_param_tangents(dt_u8, dt_d6, u8, d6)
            if _can_fuse_jvp((dqc, dv, dx, dext, *dt_u8, *dt_d6)):
                return p_val_jvp.bind(
                    qv, v, x, ext, *u8,
                    _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(dx, x),
                    _mat_tan(dext, ext) if has_ext else _empty(qv.dtype),
                    *dp10,
                    model_ref=model_ref, param_mask=param_mask, group_count=1, threads=threads,
                )
            y = p_primal.bind(*primals, model_ref=model_ref, param_mask=param_mask, threads=threads)
            dy = p_jvp.bind(
                qv, v, x, ext, *u8,
                _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(dx, x),
                _mat_tan(dext, ext) if has_ext else _empty(qv.dtype),
                *dp10,
                model_ref=model_ref, param_mask=param_mask, group_count=1, threads=threads,
            )
            return y, dy

        def _transpose_rule(ct, *args, model_ref, param_mask, group_count, threads):
            assert group_count == 1
            q, v, x, ext = args[:4]
            u8 = args[4:12]
            dq, dv, dx, dext = args[12:16]
            dp10 = args[16:26]
            if _is_zero(ct):
                return (
                    *(None,) * 12,
                    ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                    ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                    ad.Zero(dx.aval) if ad.is_undefined_primal(dx) else None,
                    ad.Zero(dext.aval) if ad.is_undefined_primal(dext) else None,
                    *(ad.Zero(t.aval) if ad.is_undefined_primal(t) else None for t in dp10),
                )
            grad_mask = _transpose_param_mask(dp10)
            want_ext = ad.is_undefined_primal(dext)
            qb, vb, xb, ext_bar, *g10 = p_vjp.bind(
                q, v, x, ext, ct, *u8,
                model_ref=model_ref, param_mask=param_mask, grad_mask=grad_mask,
                want_ext_bar=want_ext, threads=threads,
            )
            if want_ext and negate_ext_bar:
                ext_bar = -ext_bar
            return (
                *(None,) * 12,
                qb if ad.is_undefined_primal(dq) else None,
                vb if ad.is_undefined_primal(dv) else None,
                xb if ad.is_undefined_primal(dx) else None,
                ext_bar if want_ext else None,
                *_transpose_param_returns(dp10, g10),
            )

        ad.primitive_jvps[p_primal] = _jvp_rule
        ad.primitive_transposes[p_jvp] = _transpose_rule
        return p_primal, p_jvp, p_val_jvp, p_vjp

    param_rnea_p, param_rnea_jvp_p, param_rnea_val_jvp_p, param_rnea_vjp_p = _make_param_dyn_family("rnea", negate_ext_bar=True)
    param_aba_p, param_aba_jvp_p, param_aba_val_jvp_p, param_aba_vjp_p = _make_param_dyn_family("aba", negate_ext_bar=False)

    # ---- param_step ------------------------------------------------------------------------
    # Primal args (19): (qv, qc, v, tau, ext, u8[0..7], d6[0..5]) -> (qn_val, qn_car, vn)
    param_step_p = jcore.Primitive("articulus_param_step")
    param_step_p.multiple_results = True
    param_step_p.def_abstract_eval(
        lambda qv, *rest, model_ref, param_mask, dt, threads: (
            ShapedArray((qv.shape[0], model_ref.nq), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
        )
    )
    _register_step_ffi(
        param_step_p,
        "articulus.param_step",
        drop_indices=(1, 13, 14, 15, 16, 17, 18),
        attr_keys=("param_mask", "dt"),
    )

    # JVP args (27): primals (q, v, tau, ext, vn, u8[0..7]) [13] + tangents (dq, dv, dtau, dext, dp[0..9]) [14]
    # FFI order (26, drops vn at idx 4): (q, v, tau, ext, dq, dv, dtau, dext, u8[0..7], dp[0..9])
    param_step_jvp_p = jcore.Primitive("articulus_param_step_jvp")
    param_step_jvp_p.multiple_results = True
    param_step_jvp_p.def_abstract_eval(
        lambda q, *rest, model_ref, param_mask, dt, group_count, threads: (
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
        )
    )
    param_step_jvp_p.def_impl(partial(xla.apply_primitive, param_step_jvp_p))
    batching.primitive_batchers[param_step_jvp_p] = _make_jvp_group_batcher(param_step_jvp_p, n_primals=13)

    def _pstep_jvp_lower(platform: str):
        def _rule(ctx, *ops, model_ref, param_mask, dt, group_count, threads):
            # ops: [0..3]=q,v,tau,ext; [4]=vn(drop); [5..12]=u8; [13..16]=dq..dext; [17..26]=dp10
            perm = (0, 1, 2, 3, 13, 14, 15, 16, *range(5, 13), *range(17, 27))
            reord = tuple(ops[i] for i in perm)
            av_reord = tuple(ctx.avals_in[i] for i in perm)
            extra = {"param_mask": param_mask, "dt": dt, "group_count": group_count}
            if platform == "cpu":
                extra["threads"] = threads
            return ffi_lower(
                "articulus.param_step_jvp", ctx, reord, platform=platform,
                model_ref=model_ref, avals_in=av_reord, extra_attrs=extra,
            )

        return _rule

    mlir.register_lowering(param_step_jvp_p, _pstep_jvp_lower("cpu"), platform="cpu")
    mlir.register_lowering(param_step_jvp_p, _pstep_jvp_lower("cuda"), platform="cuda")

    param_step_val_jvp_p = jcore.Primitive("articulus_param_step_val_jvp")
    param_step_val_jvp_p.multiple_results = True
    param_step_val_jvp_p.def_abstract_eval(
        lambda q, *rest, model_ref, param_mask, dt, group_count, threads: (
            ShapedArray((q.shape[0], model_ref.nq), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
        )
    )
    param_step_val_jvp_p.def_impl(partial(xla.apply_primitive, param_step_val_jvp_p))
    _pstep_val_jvp_fallback = _make_batcher(param_step_val_jvp_p)

    def _pstep_val_jvp_batcher(vals, bdims, **params):
        prim_vals, tang_vals = vals[:12], vals[12:]
        prim_bdims, tang_bdims = bdims[:12], bdims[12:]
        if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
            p_params = {k: v for k, v in params.items() if k != "group_count"}
            qn_val, qn_car, vn = param_step_p.bind(
                prim_vals[0], prim_vals[1], *prim_vals[1:], *(prim_vals[0],) * 6, **p_params
            )
            dqn, dvn = jax.vmap(
                lambda *ts: param_step_jvp_p.bind(*prim_vals[:4], vn, *prim_vals[4:], *ts, **params),
                in_axes=tang_bdims,
            )(*tang_vals)
            return (qn_val, qn_car, vn, dqn, dvn), (None, None, None, 0, 0)
        return _pstep_val_jvp_fallback(vals, bdims, **params)

    batching.primitive_batchers[param_step_val_jvp_p] = _pstep_val_jvp_batcher

    def _pstep_val_jvp_lower(platform: str):
        def _rule(ctx, *ops, model_ref, param_mask, dt, group_count, threads):
            perm = (0, 1, 2, 3, 12, 13, 14, 15, *range(4, 12), *range(16, 26))
            reord = tuple(ops[i] for i in perm)
            av_reord = tuple(ctx.avals_in[i] for i in perm)
            ffi_av_out = (ctx.avals_out[0], *ctx.avals_out[2:])
            extra = {"param_mask": param_mask, "dt": dt, "group_count": group_count}
            if platform == "cpu":
                extra["threads"] = threads
            ffi_res = ffi_lower(
                "articulus.param_step_val_jvp", ctx, reord, platform=platform,
                model_ref=model_ref, avals_in=av_reord, avals_out=ffi_av_out, extra_attrs=extra,
            )
            qn_val = ffi_res[0]
            car_fn = mlir.lower_fun(make_step_carrier_fn(model_ref), multiple_results=False)
            sub_ctx = ctx.replace(avals_in=[ctx.avals_out[0]], avals_out=[ctx.avals_out[1]])
            (qn_car,) = car_fn(sub_ctx, qn_val)
            return (qn_val, qn_car, *ffi_res[1:])

        return _rule

    mlir.register_lowering(param_step_val_jvp_p, _pstep_val_jvp_lower("cpu"), platform="cpu")
    mlir.register_lowering(param_step_val_jvp_p, _pstep_val_jvp_lower("cuda"), platform="cuda")

    def _pstep_val_jvp_pe_rule(saveable, unks_in, inst_in, eqn):
        if not any(unks_in):
            return eqn, None, [False] * 5, [False] * 5, []
        if any(unks_in[:12]):
            res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
            return None, eqn, [True] * 5, [True] * 5, res
        prim_ins, tang_ins = list(eqn.invars[:12]), list(eqn.invars[12:])
        qn_val_out, qn_car_out, vn_out, dqn_out, dvn_out = eqn.outvars
        p_params = {k: v for k, v in eqn.params.items() if k != "group_count"}
        eqn1 = eqn.replace(
            primitive=param_step_p,
            invars=[prim_ins[0], prim_ins[1], *prim_ins[1:], *(prim_ins[0],) * 6],
            outvars=[qn_val_out, qn_car_out, vn_out],
            params=p_params,
        )
        eqn2 = eqn.replace(
            primitive=param_step_jvp_p,
            invars=[*prim_ins[:4], vn_out, *prim_ins[4:], *tang_ins],
            outvars=[dqn_out, dvn_out],
        )
        res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
        res.append(vn_out)
        return eqn1, eqn2, [False, False, False, True, True], [False, False, False, True, True], res

    _src_pe.partial_eval_jaxpr_custom_rules[param_step_val_jvp_p] = _pstep_val_jvp_pe_rule

    # VJP args (15): (q, v, tau, ext, vn, qnb, vnb, u8[0..7]) -> 14 outputs
    param_step_vjp_p = jcore.Primitive("articulus_param_step_vjp")
    param_step_vjp_p.multiple_results = True
    param_step_vjp_p.def_abstract_eval(
        lambda q, *rest, model_ref, param_mask, dt, grad_mask, want_ext_bar, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.num_bodies, 6), q.dtype) if want_ext_bar else _empty_aval(q.dtype),
            *_split_p10_vjp_avals(q.shape[0], q.dtype, model_ref, grad_mask),
        )
    )
    _register_ffi(param_step_vjp_p, "articulus.param_step_vjp", attr_keys=("param_mask", "dt"))

    def _pstep_jvp(primals, tangents, *, model_ref, param_mask, dt, threads):
        qv, qc, v, tau, ext = primals[:5]
        u8, d6 = primals[5:13], primals[13:19]
        _dqv, dqc, dv, dtau, dext = tangents[:5]
        dt_u8, dt_d6 = tangents[5:13], tangents[13:19]
        has_ext = not _is_empty(ext)
        any_state = (not _is_zero(dqc)) or (not _is_zero(dv)) or (not _is_zero(dtau)) or (has_ext and not _is_zero(dext))
        any_param = _any_param_tangent_nonzero(dt_u8, dt_d6, u8, d6)
        if not any_state and not any_param:
            qn_val, qn_car, vn = param_step_p.bind(
                *primals, model_ref=model_ref, param_mask=param_mask, dt=dt, threads=threads
            )
            return (qn_val, qn_car, vn), (_zero_like(qn_val), _zero_like(qn_car), _zero_like(vn))
        dp10 = _extract_param_tangents(dt_u8, dt_d6, u8, d6)
        if _can_fuse_jvp((dqc, dv, dtau, dext, *dt_u8, *dt_d6)):
            qn_val, qn_car, vn, dqn, dvn = param_step_val_jvp_p.bind(
                qv, v, tau, ext, *u8,
                _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(dtau, tau),
                _mat_tan(dext, ext) if has_ext else _empty(qv.dtype),
                *dp10,
                model_ref=model_ref, param_mask=param_mask, dt=dt, group_count=1, threads=threads,
            )
            return (qn_val, qn_car, vn), (_zero_like(qn_val), dqn, dvn)
        qn_val, qn_car, vn = param_step_p.bind(
            *primals, model_ref=model_ref, param_mask=param_mask, dt=dt, threads=threads
        )
        dqn, dvn = param_step_jvp_p.bind(
            qv, v, tau, ext, vn, *u8,
            _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(dtau, tau),
            _mat_tan(dext, ext) if has_ext else _empty(qv.dtype),
            *dp10,
            model_ref=model_ref, param_mask=param_mask, dt=dt, group_count=1, threads=threads,
        )
        return (qn_val, qn_car, vn), (_zero_like(qn_val), dqn, dvn)

    def _pstep_transpose(cts, *args, model_ref, param_mask, dt, group_count, threads):
        assert group_count == 1
        q, v, tau, ext, vn = args[:5]
        u8 = args[5:13]
        dq, dv, dtau, dext = args[13:17]
        dp10 = args[17:27]
        qnb, vnb = cts
        if _is_zero(qnb) and _is_zero(vnb):
            return (
                *(None,) * 13,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                ad.Zero(dtau.aval) if ad.is_undefined_primal(dtau) else None,
                ad.Zero(dext.aval) if ad.is_undefined_primal(dext) else None,
                *(ad.Zero(t.aval) if ad.is_undefined_primal(t) else None for t in dp10),
            )
        grad_mask = _transpose_param_mask(dp10)
        want_ext = ad.is_undefined_primal(dext)
        qb, vb, tb, ext_bar, *g10 = param_step_vjp_p.bind(
            q, v, tau, ext, vn, _mat_opt_ct(qnb, q.dtype), _mat_opt_ct(vnb, q.dtype), *u8,
            model_ref=model_ref, param_mask=param_mask, dt=dt, grad_mask=grad_mask,
            want_ext_bar=want_ext, threads=threads,
        )
        return (
            *(None,) * 13,
            qb if ad.is_undefined_primal(dq) else None,
            vb if ad.is_undefined_primal(dv) else None,
            tb if ad.is_undefined_primal(dtau) else None,
            ext_bar if want_ext else None,
            *_transpose_param_returns(dp10, g10),
        )

    ad.primitive_jvps[param_step_p] = _pstep_jvp
    ad.primitive_transposes[param_step_jvp_p] = _pstep_transpose

    # ---- param_constrained_aba -------------------------------------------------------------
    # Primal args (21): (qv, qc, v, tau, ext, refs, guess, u8[0..7], d6[0..5])
    # FFI drops (1, 15, 16, 17, 18, 19, 20) -> 14 FFI args!
    param_constrained_aba_p = jcore.Primitive("articulus_param_constrained_aba")
    param_constrained_aba_p.multiple_results = True
    param_constrained_aba_p.def_abstract_eval(
        lambda qv, *rest, model_ref, contact_ref, param_mask, settings, threads: (
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], contact_ref.force_dimension), qv.dtype),
        )
    )
    _register_ffi(
        param_constrained_aba_p,
        "articulus.param_constrained_aba",
        drop_indices=(1, 15, 16, 17, 18, 19, 20),
        has_contacts=True,
        has_settings=True,
        attr_keys=("param_mask",),
    )

    # JVP args (28): primals (q, v, tau, ext, refs, guess, u8[0..7]) [14] + tangents (dq, dv, dtau, dext, dp[0..9]) [14]
    # FFI order: (q..guess [0..5], dq..dext [14..17], u8 [6..13], dp10 [18..27])
    param_constrained_aba_jvp_p = jcore.Primitive("articulus_param_constrained_aba_jvp")
    param_constrained_aba_jvp_p.multiple_results = True
    param_constrained_aba_jvp_p.def_abstract_eval(
        lambda q, *rest, model_ref, contact_ref, param_mask, settings, group_count, threads: (
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    param_constrained_aba_jvp_p.def_impl(partial(xla.apply_primitive, param_constrained_aba_jvp_p))
    batching.primitive_batchers[param_constrained_aba_jvp_p] = _make_jvp_group_batcher(
        param_constrained_aba_jvp_p, n_primals=14
    )

    def _pcaba_jvp_lower(platform: str):
        def _rule(ctx, *ops, model_ref, contact_ref, param_mask, settings, group_count, threads):
            perm = (*range(0, 6), 14, 15, 16, 17, *range(6, 14), *range(18, 28))
            reord = tuple(ops[i] for i in perm)
            av_reord = tuple(ctx.avals_in[i] for i in perm)
            extra = {"param_mask": param_mask, "group_count": group_count}
            if platform == "cpu":
                extra["threads"] = threads
            return ffi_lower(
                "articulus.param_constrained_aba_jvp", ctx, reord, platform=platform,
                model_ref=model_ref, contact_ref=contact_ref, settings=settings,
                avals_in=av_reord, extra_attrs=extra,
            )

        return _rule

    mlir.register_lowering(param_constrained_aba_jvp_p, _pcaba_jvp_lower("cpu"), platform="cpu")
    mlir.register_lowering(param_constrained_aba_jvp_p, _pcaba_jvp_lower("cuda"), platform="cuda")

    param_constrained_aba_val_jvp_p = jcore.Primitive("articulus_param_constrained_aba_val_jvp")
    param_constrained_aba_val_jvp_p.multiple_results = True
    param_constrained_aba_val_jvp_p.def_abstract_eval(
        lambda q, *rest, model_ref, contact_ref, param_mask, settings, group_count, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], contact_ref.force_dimension), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    param_constrained_aba_val_jvp_p.def_impl(partial(xla.apply_primitive, param_constrained_aba_val_jvp_p))
    _pcaba_val_jvp_fallback = _make_batcher(param_constrained_aba_val_jvp_p)

    def _pcaba_val_jvp_batcher(vals, bdims, **params):
        prim_vals, tang_vals = vals[:14], vals[14:]
        prim_bdims, tang_bdims = bdims[:14], bdims[14:]
        if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
            p_params = {k: v for k, v in params.items() if k != "group_count"}
            a, lam = param_constrained_aba_p.bind(
                prim_vals[0], prim_vals[1], *prim_vals[1:], *(prim_vals[0],) * 6, **p_params
            )
            t_res = jax.vmap(
                lambda *ts: param_constrained_aba_jvp_p.bind(*prim_vals, *ts, **params),
                in_axes=tang_bdims,
            )(*tang_vals)
            return (a, lam, *t_res), (None, None, 0, 0)
        return _pcaba_val_jvp_fallback(vals, bdims, **params)

    batching.primitive_batchers[param_constrained_aba_val_jvp_p] = _pcaba_val_jvp_batcher

    def _pcaba_val_jvp_lower(platform: str):
        def _rule(ctx, *ops, model_ref, contact_ref, param_mask, settings, group_count, threads):
            perm = (*range(0, 6), 14, 15, 16, 17, *range(6, 14), *range(18, 28))
            reord = tuple(ops[i] for i in perm)
            av_reord = tuple(ctx.avals_in[i] for i in perm)
            extra = {"param_mask": param_mask, "group_count": group_count}
            if platform == "cpu":
                extra["threads"] = threads
            return ffi_lower(
                "articulus.param_constrained_aba_val_jvp", ctx, reord, platform=platform,
                model_ref=model_ref, contact_ref=contact_ref, settings=settings,
                avals_in=av_reord, extra_attrs=extra,
            )

        return _rule

    mlir.register_lowering(param_constrained_aba_val_jvp_p, _pcaba_val_jvp_lower("cpu"), platform="cpu")
    mlir.register_lowering(param_constrained_aba_val_jvp_p, _pcaba_val_jvp_lower("cuda"), platform="cuda")

    def _pcaba_val_jvp_pe_rule(saveable, unks_in, inst_in, eqn):
        if not any(unks_in):
            return eqn, None, [False] * 4, [False] * 4, []
        if any(unks_in[:14]):
            res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
            return None, eqn, [True] * 4, [True] * 4, res
        prim_ins, tang_ins = list(eqn.invars[:14]), list(eqn.invars[14:])
        a_out, lam_out, da_out, dlam_out = eqn.outvars
        p_params = {k: v for k, v in eqn.params.items() if k != "group_count"}
        eqn1 = eqn.replace(
            primitive=param_constrained_aba_p,
            invars=[prim_ins[0], prim_ins[1], *prim_ins[1:], *(prim_ins[0],) * 6],
            outvars=[a_out, lam_out],
            params=p_params,
        )
        eqn2 = eqn.replace(
            primitive=param_constrained_aba_jvp_p,
            invars=[*prim_ins, *tang_ins],
            outvars=[da_out, dlam_out],
        )
        res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
        return eqn1, eqn2, [False, False, True, True], [False, False, True, True], res

    _src_pe.partial_eval_jaxpr_custom_rules[param_constrained_aba_val_jvp_p] = _pcaba_val_jvp_pe_rule

    # VJP args (16): (q, v, tau, ext, refs, guess, a_bar, lam_bar, u8[0..7]) -> 14 outputs
    param_constrained_aba_vjp_p = jcore.Primitive("articulus_param_constrained_aba_vjp")
    param_constrained_aba_vjp_p.multiple_results = True
    param_constrained_aba_vjp_p.def_abstract_eval(
        lambda q, *rest, model_ref, contact_ref, param_mask, settings, grad_mask, want_ext_bar, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.num_bodies, 6), q.dtype) if want_ext_bar else _empty_aval(q.dtype),
            *_split_p10_vjp_avals(q.shape[0], q.dtype, model_ref, grad_mask),
        )
    )
    _register_ffi(
        param_constrained_aba_vjp_p,
        "articulus.param_constrained_aba_vjp",
        has_contacts=True,
        has_settings=True,
        attr_keys=("param_mask",),
    )

    def _pcaba_jvp(primals, tangents, *, model_ref, contact_ref, param_mask, settings, threads):
        qv, qc, v, tau, ext, refs, guess = primals[:7]
        u8, d6 = primals[7:15], primals[15:21]
        _dqv, dqc, dv, dtau, dext, _drefs, _dg = tangents[:7]
        dt_u8, dt_d6 = tangents[7:15], tangents[15:21]
        has_ext = not _is_empty(ext)
        any_state = (not _is_zero(dqc)) or (not _is_zero(dv)) or (not _is_zero(dtau)) or (has_ext and not _is_zero(dext))
        any_param = _any_param_tangent_nonzero(dt_u8, dt_d6, u8, d6)
        if not any_state and not any_param:
            a, lam = param_constrained_aba_p.bind(
                *primals, model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
                settings=settings, threads=threads,
            )
            return (a, lam), (_zero_like(a), _zero_like(lam))
        dp10 = _extract_param_tangents(dt_u8, dt_d6, u8, d6)
        if _can_fuse_jvp((dqc, dv, dtau, dext, *dt_u8, *dt_d6)):
            a, lam, da, dlam = param_constrained_aba_val_jvp_p.bind(
                qv, v, tau, ext, refs, guess, *u8,
                _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(dtau, tau),
                _mat_tan(dext, ext) if has_ext else _empty(qv.dtype),
                *dp10,
                model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
                settings=settings, group_count=1, threads=threads,
            )
            return (a, lam), (da, dlam)
        a, lam = param_constrained_aba_p.bind(
            *primals, model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
            settings=settings, threads=threads,
        )
        da, dlam = param_constrained_aba_jvp_p.bind(
            qv, v, tau, ext, refs, guess, *u8,
            _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(dtau, tau),
            _mat_tan(dext, ext) if has_ext else _empty(qv.dtype),
            *dp10,
            model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
            settings=settings, group_count=1, threads=threads,
        )
        return (a, lam), (da, dlam)

    def _pcaba_transpose(cts, *args, model_ref, contact_ref, param_mask, settings, group_count, threads):
        assert group_count == 1
        q, v, tau, ext, refs, guess = args[:6]
        u8 = args[6:14]
        dq, dv, dtau, dext = args[14:18]
        dp10 = args[18:28]
        ab, lb = cts
        if _is_zero(ab) and _is_zero(lb):
            return (
                *(None,) * 14,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                ad.Zero(dtau.aval) if ad.is_undefined_primal(dtau) else None,
                ad.Zero(dext.aval) if ad.is_undefined_primal(dext) else None,
                *(ad.Zero(t.aval) if ad.is_undefined_primal(t) else None for t in dp10),
            )
        grad_mask = _transpose_param_mask(dp10)
        want_ext = ad.is_undefined_primal(dext)
        nv_aval = ShapedArray((q.shape[0], model_ref.nv), q.dtype)
        qb, vb, tb, ext_bar, *g10 = param_constrained_aba_vjp_p.bind(
            q, v, tau, ext, refs, guess, _mat_ct(ab, nv_aval), _mat_opt_ct(lb, q.dtype), *u8,
            model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
            settings=settings, grad_mask=grad_mask, want_ext_bar=want_ext, threads=threads,
        )
        return (
            *(None,) * 14,
            qb if ad.is_undefined_primal(dq) else None,
            vb if ad.is_undefined_primal(dv) else None,
            tb if ad.is_undefined_primal(dtau) else None,
            ext_bar if want_ext else None,
            *_transpose_param_returns(dp10, g10),
        )

    ad.primitive_jvps[param_constrained_aba_p] = _pcaba_jvp
    ad.primitive_transposes[param_constrained_aba_jvp_p] = _pcaba_transpose

    # ---- param_impulse_dynamics ------------------------------------------------------------
    # Primal args (18): (qv, qc, v, guess, u8[0..7], d6[0..5]) -> FFI drops (1, 12..17) -> 11 FFI args!
    param_impulse_dynamics_p = jcore.Primitive("articulus_param_impulse_dynamics")
    param_impulse_dynamics_p.multiple_results = True
    param_impulse_dynamics_p.def_abstract_eval(
        lambda qv, *rest, model_ref, contact_ref, param_mask, settings, restitution, threads: (
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], contact_ref.force_dimension), qv.dtype),
        )
    )
    _register_ffi(
        param_impulse_dynamics_p,
        "articulus.param_impulse_dynamics",
        drop_indices=(1, 12, 13, 14, 15, 16, 17),
        has_contacts=True,
        has_settings=True,
        attr_keys=("param_mask", "restitution"),
    )

    # JVP args (23): primals (q, v, guess, u8[0..7]) [11] + tangents (dq, dv, dp[0..9]) [12]
    # FFI order: (q, v, guess, dq, dv, u8, dp10)
    param_impulse_dynamics_jvp_p = jcore.Primitive("articulus_param_impulse_dynamics_jvp")
    param_impulse_dynamics_jvp_p.multiple_results = True
    param_impulse_dynamics_jvp_p.def_abstract_eval(
        lambda q, *rest, model_ref, contact_ref, param_mask, settings, restitution, group_count, threads: (
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    param_impulse_dynamics_jvp_p.def_impl(partial(xla.apply_primitive, param_impulse_dynamics_jvp_p))
    batching.primitive_batchers[param_impulse_dynamics_jvp_p] = _make_jvp_group_batcher(
        param_impulse_dynamics_jvp_p, n_primals=11
    )

    def _pimp_jvp_lower(platform: str):
        def _rule(ctx, *ops, model_ref, contact_ref, param_mask, settings, restitution, group_count, threads):
            perm = (0, 1, 2, 11, 12, *range(3, 11), *range(13, 23))
            reord = tuple(ops[i] for i in perm)
            av_reord = tuple(ctx.avals_in[i] for i in perm)
            extra = {"param_mask": param_mask, "restitution": restitution, "group_count": group_count}
            if platform == "cpu":
                extra["threads"] = threads
            return ffi_lower(
                "articulus.param_impulse_dynamics_jvp", ctx, reord, platform=platform,
                model_ref=model_ref, contact_ref=contact_ref, settings=settings,
                avals_in=av_reord, extra_attrs=extra,
            )

        return _rule

    mlir.register_lowering(param_impulse_dynamics_jvp_p, _pimp_jvp_lower("cpu"), platform="cpu")
    mlir.register_lowering(param_impulse_dynamics_jvp_p, _pimp_jvp_lower("cuda"), platform="cuda")

    param_impulse_dynamics_val_jvp_p = jcore.Primitive("articulus_param_impulse_dynamics_val_jvp")
    param_impulse_dynamics_val_jvp_p.multiple_results = True
    param_impulse_dynamics_val_jvp_p.def_abstract_eval(
        lambda q, *rest, model_ref, contact_ref, param_mask, settings, restitution, group_count, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], contact_ref.force_dimension), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    param_impulse_dynamics_val_jvp_p.def_impl(partial(xla.apply_primitive, param_impulse_dynamics_val_jvp_p))
    _pimp_val_jvp_fallback = _make_batcher(param_impulse_dynamics_val_jvp_p)

    def _pimp_val_jvp_batcher(vals, bdims, **params):
        prim_vals, tang_vals = vals[:11], vals[11:]
        prim_bdims, tang_bdims = bdims[:11], bdims[11:]
        if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
            p_params = {k: v for k, v in params.items() if k != "group_count"}
            vp, imp = param_impulse_dynamics_p.bind(
                prim_vals[0], prim_vals[1], *prim_vals[1:], *(prim_vals[0],) * 6, **p_params
            )
            t_res = jax.vmap(
                lambda *ts: param_impulse_dynamics_jvp_p.bind(*prim_vals, *ts, **params),
                in_axes=tang_bdims,
            )(*tang_vals)
            return (vp, imp, *t_res), (None, None, 0, 0)
        return _pimp_val_jvp_fallback(vals, bdims, **params)

    batching.primitive_batchers[param_impulse_dynamics_val_jvp_p] = _pimp_val_jvp_batcher

    def _pimp_val_jvp_lower(platform: str):
        def _rule(ctx, *ops, model_ref, contact_ref, param_mask, settings, restitution, group_count, threads):
            perm = (0, 1, 2, 11, 12, *range(3, 11), *range(13, 23))
            reord = tuple(ops[i] for i in perm)
            av_reord = tuple(ctx.avals_in[i] for i in perm)
            extra = {"param_mask": param_mask, "restitution": restitution, "group_count": group_count}
            if platform == "cpu":
                extra["threads"] = threads
            return ffi_lower(
                "articulus.param_impulse_dynamics_val_jvp", ctx, reord, platform=platform,
                model_ref=model_ref, contact_ref=contact_ref, settings=settings,
                avals_in=av_reord, extra_attrs=extra,
            )

        return _rule

    mlir.register_lowering(param_impulse_dynamics_val_jvp_p, _pimp_val_jvp_lower("cpu"), platform="cpu")
    mlir.register_lowering(param_impulse_dynamics_val_jvp_p, _pimp_val_jvp_lower("cuda"), platform="cuda")

    def _pimp_val_jvp_pe_rule(saveable, unks_in, inst_in, eqn):
        if not any(unks_in):
            return eqn, None, [False] * 4, [False] * 4, []
        if any(unks_in[:11]):
            res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
            return None, eqn, [True] * 4, [True] * 4, res
        prim_ins, tang_ins = list(eqn.invars[:11]), list(eqn.invars[11:])
        vp_out, imp_out, dvp_out, dimp_out = eqn.outvars
        p_params = {k: v for k, v in eqn.params.items() if k != "group_count"}
        eqn1 = eqn.replace(
            primitive=param_impulse_dynamics_p,
            invars=[prim_ins[0], prim_ins[1], *prim_ins[1:], *(prim_ins[0],) * 6],
            outvars=[vp_out, imp_out],
            params=p_params,
        )
        eqn2 = eqn.replace(
            primitive=param_impulse_dynamics_jvp_p,
            invars=[*prim_ins, *tang_ins],
            outvars=[dvp_out, dimp_out],
        )
        res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
        return eqn1, eqn2, [False, False, True, True], [False, False, True, True], res

    _src_pe.partial_eval_jaxpr_custom_rules[param_impulse_dynamics_val_jvp_p] = _pimp_val_jvp_pe_rule

    # VJP args (13): (q, v, guess, vpb, impb, u8[0..7]) -> 12 outputs (qb, vb, g[0..9])
    param_impulse_dynamics_vjp_p = jcore.Primitive("articulus_param_impulse_dynamics_vjp")
    param_impulse_dynamics_vjp_p.multiple_results = True
    param_impulse_dynamics_vjp_p.def_abstract_eval(
        lambda q, *rest, model_ref, contact_ref, param_mask, settings, restitution, grad_mask, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            *_split_p10_vjp_avals(q.shape[0], q.dtype, model_ref, grad_mask),
        )
    )
    _register_ffi(
        param_impulse_dynamics_vjp_p,
        "articulus.param_impulse_dynamics_vjp",
        has_contacts=True,
        has_settings=True,
        attr_keys=("param_mask", "restitution"),
    )

    def _pimp_jvp(primals, tangents, *, model_ref, contact_ref, param_mask, settings, restitution, threads):
        qv, qc, v, guess = primals[:4]
        u8, d6 = primals[4:12], primals[12:18]
        _dqv, dqc, dv, _dg = tangents[:4]
        dt_u8, dt_d6 = tangents[4:12], tangents[12:18]
        any_state = (not _is_zero(dqc)) or (not _is_zero(dv))
        any_param = _any_param_tangent_nonzero(dt_u8, dt_d6, u8, d6)
        if not any_state and not any_param:
            vp, imp = param_impulse_dynamics_p.bind(
                *primals, model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
                settings=settings, restitution=restitution, threads=threads,
            )
            return (vp, imp), (_zero_like(vp), _zero_like(imp))
        dp10 = _extract_param_tangents(dt_u8, dt_d6, u8, d6)
        if _can_fuse_jvp((dqc, dv, *dt_u8, *dt_d6)):
            vp, imp, dvp, dimp = param_impulse_dynamics_val_jvp_p.bind(
                qv, v, guess, *u8, _mat_tan(dqc, qc), _mat_tan(dv, v), *dp10,
                model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
                settings=settings, restitution=restitution, group_count=1, threads=threads,
            )
            return (vp, imp), (dvp, dimp)
        vp, imp = param_impulse_dynamics_p.bind(
            *primals, model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
            settings=settings, restitution=restitution, threads=threads,
        )
        dvp, dimp = param_impulse_dynamics_jvp_p.bind(
            qv, v, guess, *u8, _mat_tan(dqc, qc), _mat_tan(dv, v), *dp10,
            model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
            settings=settings, restitution=restitution, group_count=1, threads=threads,
        )
        return (vp, imp), (dvp, dimp)

    def _pimp_transpose(cts, *args, model_ref, contact_ref, param_mask, settings, restitution, group_count, threads):
        assert group_count == 1
        q, v, guess = args[:3]
        u8 = args[3:11]
        dq, dv = args[11:13]
        dp10 = args[13:23]
        vpb, impb = cts
        if _is_zero(vpb) and _is_zero(impb):
            return (
                *(None,) * 11,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                *(ad.Zero(t.aval) if ad.is_undefined_primal(t) else None for t in dp10),
            )
        grad_mask = _transpose_param_mask(dp10)
        nv_aval = ShapedArray((q.shape[0], model_ref.nv), q.dtype)
        qb, vb, *g10 = param_impulse_dynamics_vjp_p.bind(
            q, v, guess, _mat_ct(vpb, nv_aval), _mat_opt_ct(impb, q.dtype), *u8,
            model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
            settings=settings, restitution=restitution, grad_mask=grad_mask, threads=threads,
        )
        return (
            *(None,) * 11,
            qb if ad.is_undefined_primal(dq) else None,
            vb if ad.is_undefined_primal(dv) else None,
            *_transpose_param_returns(dp10, g10),
        )

    ad.primitive_jvps[param_impulse_dynamics_p] = _pimp_jvp
    ad.primitive_transposes[param_impulse_dynamics_jvp_p] = _pimp_transpose

    # ---- param_constrained_step ------------------------------------------------------------
    # Primal args (21): (qv, qc, v, tau, ext, refs, guess, u8[0..7], d6[0..5]) -> (qn_val, qn_car, vn, lam)
    param_constrained_step_p = jcore.Primitive("articulus_param_constrained_step")
    param_constrained_step_p.multiple_results = True
    param_constrained_step_p.def_abstract_eval(
        lambda qv, *rest, model_ref, contact_ref, param_mask, settings, dt, threads: (
            ShapedArray((qv.shape[0], model_ref.nq), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], contact_ref.force_dimension), qv.dtype),
        )
    )
    _register_step_ffi(
        param_constrained_step_p,
        "articulus.param_constrained_step",
        drop_indices=(1, 15, 16, 17, 18, 19, 20),
        has_contacts=True,
        has_settings=True,
        attr_keys=("param_mask", "dt"),
        extra_outputs_after_vn=1,
    )

    # JVP args (29): primals (q, v, tau, ext, refs, guess, vn, u8[0..7]) [15] + tangents (dq..dext, dp10) [14]
    # FFI order (28, drops vn at 6): (q..guess [0..5], dq..dext [15..18], u8 [7..14], dp10 [19..28])
    param_constrained_step_jvp_p = jcore.Primitive("articulus_param_constrained_step_jvp")
    param_constrained_step_jvp_p.multiple_results = True
    param_constrained_step_jvp_p.def_abstract_eval(
        lambda q, *rest, model_ref, contact_ref, param_mask, settings, dt, group_count, threads: (
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    param_constrained_step_jvp_p.def_impl(partial(xla.apply_primitive, param_constrained_step_jvp_p))
    batching.primitive_batchers[param_constrained_step_jvp_p] = _make_jvp_group_batcher(
        param_constrained_step_jvp_p, n_primals=15
    )

    def _pcstep_jvp_lower(platform: str):
        def _rule(ctx, *ops, model_ref, contact_ref, param_mask, settings, dt, group_count, threads):
            perm = (*range(0, 6), 15, 16, 17, 18, *range(7, 15), *range(19, 29))
            reord = tuple(ops[i] for i in perm)
            av_reord = tuple(ctx.avals_in[i] for i in perm)
            extra = {"param_mask": param_mask, "dt": dt, "group_count": group_count}
            if platform == "cpu":
                extra["threads"] = threads
            return ffi_lower(
                "articulus.param_constrained_step_jvp", ctx, reord, platform=platform,
                model_ref=model_ref, contact_ref=contact_ref, settings=settings,
                avals_in=av_reord, extra_attrs=extra,
            )

        return _rule

    mlir.register_lowering(param_constrained_step_jvp_p, _pcstep_jvp_lower("cpu"), platform="cpu")
    mlir.register_lowering(param_constrained_step_jvp_p, _pcstep_jvp_lower("cuda"), platform="cuda")

    param_constrained_step_val_jvp_p = jcore.Primitive("articulus_param_constrained_step_val_jvp")
    param_constrained_step_val_jvp_p.multiple_results = True
    param_constrained_step_val_jvp_p.def_abstract_eval(
        lambda q, *rest, model_ref, contact_ref, param_mask, settings, dt, group_count, threads: (
            ShapedArray((q.shape[0], model_ref.nq), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], contact_ref.force_dimension), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0] * group_count, contact_ref.force_dimension), q.dtype),
        )
    )
    param_constrained_step_val_jvp_p.def_impl(partial(xla.apply_primitive, param_constrained_step_val_jvp_p))
    _pcstep_val_jvp_fallback = _make_batcher(param_constrained_step_val_jvp_p)

    def _pcstep_val_jvp_batcher(vals, bdims, **params):
        prim_vals, tang_vals = vals[:14], vals[14:]
        prim_bdims, tang_bdims = bdims[:14], bdims[14:]
        if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
            p_params = {k: v for k, v in params.items() if k != "group_count"}
            qn_val, qn_car, vn, lam = param_constrained_step_p.bind(
                prim_vals[0], prim_vals[1], *prim_vals[1:], *(prim_vals[0],) * 6, **p_params
            )
            t_res = jax.vmap(
                lambda *ts: param_constrained_step_jvp_p.bind(
                    *prim_vals[:6], vn, *prim_vals[6:], *ts, **params
                ),
                in_axes=tang_bdims,
            )(*tang_vals)
            return (qn_val, qn_car, vn, lam, *t_res), (None, None, None, None, 0, 0, 0)
        return _pcstep_val_jvp_fallback(vals, bdims, **params)

    batching.primitive_batchers[param_constrained_step_val_jvp_p] = _pcstep_val_jvp_batcher

    def _pcstep_val_jvp_lower(platform: str):
        def _rule(ctx, *ops, model_ref, contact_ref, param_mask, settings, dt, group_count, threads):
            perm = (*range(0, 6), 14, 15, 16, 17, *range(6, 14), *range(18, 28))
            reord = tuple(ops[i] for i in perm)
            av_reord = tuple(ctx.avals_in[i] for i in perm)
            ffi_av_out = (ctx.avals_out[0], *ctx.avals_out[2:])
            extra = {"param_mask": param_mask, "dt": dt, "group_count": group_count}
            if platform == "cpu":
                extra["threads"] = threads
            ffi_res = ffi_lower(
                "articulus.param_constrained_step_val_jvp", ctx, reord, platform=platform,
                model_ref=model_ref, contact_ref=contact_ref, settings=settings,
                avals_in=av_reord, avals_out=ffi_av_out, extra_attrs=extra,
            )
            qn_val = ffi_res[0]
            car_fn = mlir.lower_fun(make_step_carrier_fn(model_ref), multiple_results=False)
            sub_ctx = ctx.replace(avals_in=[ctx.avals_out[0]], avals_out=[ctx.avals_out[1]])
            (qn_car,) = car_fn(sub_ctx, qn_val)
            return (qn_val, qn_car, *ffi_res[1:])

        return _rule

    mlir.register_lowering(param_constrained_step_val_jvp_p, _pcstep_val_jvp_lower("cpu"), platform="cpu")
    mlir.register_lowering(param_constrained_step_val_jvp_p, _pcstep_val_jvp_lower("cuda"), platform="cuda")

    def _pcstep_val_jvp_pe_rule(saveable, unks_in, inst_in, eqn):
        if not any(unks_in):
            return eqn, None, [False] * 7, [False] * 7, []
        if any(unks_in[:14]):
            res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
            return None, eqn, [True] * 7, [True] * 7, res
        prim_ins, tang_ins = list(eqn.invars[:14]), list(eqn.invars[14:])
        qn_val_out, qn_car_out, vn_out, lam_out, dqn_out, dvn_out, dlam_out = eqn.outvars
        p_params = {k: v for k, v in eqn.params.items() if k != "group_count"}
        eqn1 = eqn.replace(
            primitive=param_constrained_step_p,
            invars=[prim_ins[0], prim_ins[1], *prim_ins[1:], *(prim_ins[0],) * 6],
            outvars=[qn_val_out, qn_car_out, vn_out, lam_out],
            params=p_params,
        )
        eqn2 = eqn.replace(
            primitive=param_constrained_step_jvp_p,
            invars=[*prim_ins[:6], vn_out, *prim_ins[6:], *tang_ins],
            outvars=[dqn_out, dvn_out, dlam_out],
        )
        res = [v for v, inst in zip(eqn.invars, inst_in) if not inst and isinstance(v, _CoreVar)]
        res.append(vn_out)
        return eqn1, eqn2, [False, False, False, False, True, True, True], [False, False, False, False, True, True, True], res

    _src_pe.partial_eval_jaxpr_custom_rules[param_constrained_step_val_jvp_p] = _pcstep_val_jvp_pe_rule

    # VJP args (18): (q, v, tau, ext, refs, guess, vn, qnb, vnb, lb, u8[0..7]) -> 14 outputs
    param_constrained_step_vjp_p = jcore.Primitive("articulus_param_constrained_step_vjp")
    param_constrained_step_vjp_p.multiple_results = True
    param_constrained_step_vjp_p.def_abstract_eval(
        lambda q, *rest, model_ref, contact_ref, param_mask, settings, dt, grad_mask, want_ext_bar, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.num_bodies, 6), q.dtype) if want_ext_bar else _empty_aval(q.dtype),
            *_split_p10_vjp_avals(q.shape[0], q.dtype, model_ref, grad_mask),
        )
    )
    _register_ffi(
        param_constrained_step_vjp_p,
        "articulus.param_constrained_step_vjp",
        has_contacts=True,
        has_settings=True,
        attr_keys=("param_mask", "dt"),
    )

    def _pcstep_jvp(primals, tangents, *, model_ref, contact_ref, param_mask, settings, dt, threads):
        qv, qc, v, tau, ext, refs, guess = primals[:7]
        u8, d6 = primals[7:15], primals[15:21]
        _dqv, dqc, dv, dtau, dext, _drefs, _dg = tangents[:7]
        dt_u8, dt_d6 = tangents[7:15], tangents[15:21]
        has_ext = not _is_empty(ext)
        any_state = (not _is_zero(dqc)) or (not _is_zero(dv)) or (not _is_zero(dtau)) or (has_ext and not _is_zero(dext))
        any_param = _any_param_tangent_nonzero(dt_u8, dt_d6, u8, d6)
        if not any_state and not any_param:
            qn_val, qn_car, vn, lam = param_constrained_step_p.bind(
                *primals, model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
                settings=settings, dt=dt, threads=threads,
            )
            return (qn_val, qn_car, vn, lam), (
                _zero_like(qn_val), _zero_like(qn_car), _zero_like(vn), _zero_like(lam)
            )
        dp10 = _extract_param_tangents(dt_u8, dt_d6, u8, d6)
        if _can_fuse_jvp((dqc, dv, dtau, dext, *dt_u8, *dt_d6)):
            qn_val, qn_car, vn, lam, dqn, dvn, dlam = param_constrained_step_val_jvp_p.bind(
                qv, v, tau, ext, refs, guess, *u8,
                _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(dtau, tau),
                _mat_tan(dext, ext) if has_ext else _empty(qv.dtype),
                *dp10,
                model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
                settings=settings, dt=dt, group_count=1, threads=threads,
            )
            return (qn_val, qn_car, vn, lam), (_zero_like(qn_val), dqn, dvn, dlam)
        qn_val, qn_car, vn, lam = param_constrained_step_p.bind(
            *primals, model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
            settings=settings, dt=dt, threads=threads,
        )
        dqn, dvn, dlam = param_constrained_step_jvp_p.bind(
            qv, v, tau, ext, refs, guess, vn, *u8,
            _mat_tan(dqc, qc), _mat_tan(dv, v), _mat_tan(dtau, tau),
            _mat_tan(dext, ext) if has_ext else _empty(qv.dtype),
            *dp10,
            model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
            settings=settings, dt=dt, group_count=1, threads=threads,
        )
        return (qn_val, qn_car, vn, lam), (_zero_like(qn_val), dqn, dvn, dlam)

    def _pcstep_transpose(cts, *args, model_ref, contact_ref, param_mask, settings, dt, group_count, threads):
        assert group_count == 1
        q, v, tau, ext, refs, guess, vn = args[:7]
        u8 = args[7:15]
        dq, dv, dtau, dext = args[15:19]
        dp10 = args[19:29]
        qnb, vnb, lb = cts
        if _is_zero(qnb) and _is_zero(vnb) and _is_zero(lb):
            return (
                *(None,) * 15,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                ad.Zero(dtau.aval) if ad.is_undefined_primal(dtau) else None,
                ad.Zero(dext.aval) if ad.is_undefined_primal(dext) else None,
                *(ad.Zero(t.aval) if ad.is_undefined_primal(t) else None for t in dp10),
            )
        grad_mask = _transpose_param_mask(dp10)
        want_ext = ad.is_undefined_primal(dext)
        qb, vb, tb, ext_bar, *g10 = param_constrained_step_vjp_p.bind(
            q, v, tau, ext, refs, guess, vn,
            _mat_opt_ct(qnb, q.dtype), _mat_opt_ct(vnb, q.dtype), _mat_opt_ct(lb, q.dtype),
            *u8,
            model_ref=model_ref, contact_ref=contact_ref, param_mask=param_mask,
            settings=settings, dt=dt, grad_mask=grad_mask, want_ext_bar=want_ext, threads=threads,
        )
        return (
            *(None,) * 15,
            qb if ad.is_undefined_primal(dq) else None,
            vb if ad.is_undefined_primal(dv) else None,
            tb if ad.is_undefined_primal(dtau) else None,
            ext_bar if want_ext else None,
            *_transpose_param_returns(dp10, g10),
        )

    ad.primitive_jvps[param_constrained_step_p] = _pcstep_jvp
    ad.primitive_transposes[param_constrained_step_jvp_p] = _pcstep_transpose
