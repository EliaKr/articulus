"""JAX Primitive definitions (abstract_eval, MLIR CPU/CUDA lowering, JVP, VJP/transpose, vmap)."""

from __future__ import annotations

from functools import partial
from typing import Any

from ._ffi import (
    ModelRef,
    _require_jax,
    concat_last,
    dtype_suffix,
    ffi_lower,
    ffi_lower_stateless,
    register_val_jvp_pe,
)

_PRIMITIVES_INITIALIZED = False

# Manifold primitives
manifold_unary_p: Any = None
manifold_decode_car_p: Any = None
manifold_unary_jvp_p: Any = None
manifold_unary_vjp_p: Any = None
manifold_binary_p: Any = None
manifold_compose_car_p: Any = None
manifold_compose_jvp_p: Any = None
manifold_compose_vjp_p: Any = None
manifold_inverse_car_p: Any = None
manifold_act_p: Any = None
manifold_log_p: Any = None
manifold_binary_jvp_p: Any = None
manifold_binary_vjp_p: Any = None

# Core dynamics primitives
rnea_p: Any = None
rnea_keep_p: Any = None
rnea_jvp_p: Any = None
rnea_vjp_p: Any = None
rnea_vjp_kept_p: Any = None

aba_p: Any = None
aba_keep_p: Any = None
aba_jvp_p: Any = None
aba_vjp_p: Any = None
aba_vjp_kept_p: Any = None

forward_velocities_p: Any = None
crba_p: Any = None
inverse_mass_matrix_p: Any = None

mass_matvec_p: Any = None
mass_matvec_jvp_p: Any = None
mass_matvec_vjp_p: Any = None

inverse_mass_matvec_p: Any = None
inverse_mass_matvec_keep_p: Any = None
inverse_mass_matvec_jvp_p: Any = None
inverse_mass_matvec_vjp_p: Any = None
inverse_mass_matvec_vjp_kept_p: Any = None

step_p: Any = None
step_keep_p: Any = None
step_jvp_p: Any = None
step_vjp_p: Any = None
step_vjp_kept_p: Any = None

nonlinear_effects_p: Any = None
nonlinear_effects_jvp_p: Any = None
nonlinear_effects_vjp_p: Any = None

generalized_gravity_p: Any = None
generalized_gravity_jvp_p: Any = None
generalized_gravity_vjp_p: Any = None

coriolis_matrix_p: Any = None
coriolis_matrix_jvp_p: Any = None
coriolis_matrix_vjp_p: Any = None

coriolis_matvec_p: Any = None
coriolis_matvec_jvp_p: Any = None
coriolis_matvec_vjp_p: Any = None

coriolis_transpose_matvec_p: Any = None
coriolis_transpose_matvec_jvp_p: Any = None
coriolis_transpose_matvec_vjp_p: Any = None

potential_energy_p: Any = None
potential_energy_grad_p: Any = None

kinetic_energy_p: Any = None
kinetic_energy_grad_p: Any = None

aba_derivatives_p: Any = None
rnea_derivatives_p: Any = None

# group_id -> (V, D, P, Z)
_GROUP_DIMS = {0: (7, 6, 3, 9), 1: (4, 3, 3, 6), 2: (3, 3, 2, 4)}


def _ensure_primitives() -> None:
    """Lazily define and register all JAX Primitives once JAX is imported."""
    global _PRIMITIVES_INITIALIZED
    global manifold_unary_p, manifold_decode_car_p, manifold_unary_jvp_p, manifold_unary_vjp_p
    global manifold_binary_p, manifold_compose_car_p, manifold_compose_jvp_p, manifold_compose_vjp_p
    global manifold_inverse_car_p, manifold_act_p, manifold_log_p
    global manifold_binary_jvp_p, manifold_binary_vjp_p
    global rnea_p, rnea_keep_p, rnea_jvp_p, rnea_vjp_p, rnea_vjp_kept_p
    global aba_p, aba_keep_p, aba_jvp_p, aba_vjp_p, aba_vjp_kept_p
    global forward_velocities_p, crba_p, inverse_mass_matrix_p
    global mass_matvec_p, mass_matvec_jvp_p, mass_matvec_vjp_p
    global inverse_mass_matvec_p, inverse_mass_matvec_keep_p, inverse_mass_matvec_jvp_p
    global inverse_mass_matvec_vjp_p, inverse_mass_matvec_vjp_kept_p
    global step_p, step_keep_p, step_jvp_p, step_vjp_p, step_vjp_kept_p
    global nonlinear_effects_p, nonlinear_effects_jvp_p, nonlinear_effects_vjp_p
    global generalized_gravity_p, generalized_gravity_jvp_p, generalized_gravity_vjp_p
    global coriolis_matrix_p, coriolis_matrix_jvp_p, coriolis_matrix_vjp_p
    global coriolis_matvec_p, coriolis_matvec_jvp_p, coriolis_matvec_vjp_p
    global coriolis_transpose_matvec_p, coriolis_transpose_matvec_jvp_p, coriolis_transpose_matvec_vjp_p
    global potential_energy_p, potential_energy_grad_p
    global kinetic_energy_p, kinetic_energy_grad_p
    global aba_derivatives_p, rnea_derivatives_p

    if _PRIMITIVES_INITIALIZED:
        return

    _require_jax()
    import jax.core as jax_core
    import jax.numpy as jnp
    from jax.extend import core as jcore
    from jax.interpreters import ad, batching, mlir, partial_eval as pe, xla

    ShapedArray = jax_core.ShapedArray

    # ---- Shared helpers ----------------------------------------------------------------------
    def _is_zero(x) -> bool:
        return type(x) is ad.Zero

    def _zero_like(val):
        return ad.Zero(ShapedArray(val.shape, val.dtype))

    def _materialize_tangent(t, primal):
        if _is_zero(t):
            return jnp.zeros(primal.shape, dtype=primal.dtype)
        return t

    def _materialize_ct(ct, aval):
        if _is_zero(ct):
            return jnp.zeros(aval.shape, dtype=aval.dtype)
        return ct

    def _can_fuse_jvp(primals, tangents) -> bool:
        for t in tangents:
            if _is_zero(t):
                continue
            cur = t
            while cur is not None:
                if isinstance(cur, pe.JaxprTracer):
                    return False
                cur = getattr(cur, "val", None)
        return True

    def _register_val_jvp_rules(
        val_jvp_prim,
        keep_prim,
        jvp_prim,
        *,
        n_primals: int,
        n_primal_outs: int,
        kept_aval_fn=None,
        opt_indices: tuple[int, ...] = (),
        extra_primal_out_indices: tuple[int, ...] = (),
        jvp_extra_params: dict[str, Any] | None = None,
    ):
        """Register vmap batcher (splitting jacfwd into primal/keep + jvp) and
        partial_eval_jaxpr_custom rule (splitting jax.checkpoint linearization into
        known primal/keep + staged jvp) for a fused `*_val_jvp` primitive.
        When `kept_aval_fn is None`, `keep_prim` is the plain primal primitive (no `kept` output)."""
        import jax
        from jax._src.core import Var
        from jax._src.interpreters import partial_eval as _pe

        fallback = _make_batcher(val_jvp_prim, opt_indices=opt_indices)

        def _batcher(vals, bdims, **params):
            prim_vals = vals[:n_primals]
            prim_bdims = bdims[:n_primals]
            tang_vals = vals[n_primals:]
            tang_bdims = bdims[n_primals:]
            if all(bd is None for bd in prim_bdims) and any(bd is not None for bd in tang_bdims):
                k_res = keep_prim.bind(prim_vals[0], prim_vals[0], *prim_vals[1:], **params)
                if kept_aval_fn is not None:
                    p_outs = k_res[:n_primal_outs]
                    kept_mid = (k_res[n_primal_outs],)
                else:
                    p_outs = k_res if keep_prim.multiple_results else (k_res,)
                    kept_mid = ()
                extra_mid = tuple(p_outs[i] for i in extra_primal_out_indices)
                jvp_params = dict(params)
                if jvp_extra_params:
                    jvp_params.update(jvp_extra_params)
                t_res = jax.vmap(
                    lambda *ts: jvp_prim.bind(*prim_vals, *extra_mid, *kept_mid, *ts, **jvp_params),
                    in_axes=tang_bdims,
                )(*tang_vals)
                if not jvp_prim.multiple_results:
                    t_res = (t_res,)
                return (*p_outs, *t_res), (*((None,) * n_primal_outs), *((0,) * len(t_res)))
            return fallback(vals, bdims, **params)

        batching.primitive_batchers[val_jvp_prim] = _batcher

        def _pe_custom_rule(saveable, unks_in, inst_in, eqn):
            prim_unks = unks_in[:n_primals]
            if not any(unks_in):
                n_out = len(eqn.outvars)
                return eqn, None, [False] * n_out, [False] * n_out, []
            if any(prim_unks):
                res = [
                    v for v, inst in zip(eqn.invars, inst_in)
                    if not inst and isinstance(v, Var)
                ]
                n_out = len(eqn.outvars)
                return None, eqn, [True] * n_out, [True] * n_out, res

            prim_ins = list(eqn.invars[:n_primals])
            tang_ins = list(eqn.invars[n_primals:])
            primal_outs = list(eqn.outvars[:n_primal_outs])
            tangent_outs = list(eqn.outvars[n_primal_outs:])

            if kept_aval_fn is not None:
                kept_var = Var(kept_aval_fn(prim_ins[0].aval, eqn.params))
                kept_out = [kept_var]
            else:
                kept_out = []
            eqn1 = eqn.replace(
                primitive=keep_prim,
                invars=[prim_ins[0], prim_ins[0], *prim_ins[1:]],
                outvars=[*primal_outs, *kept_out],
            )
            extra_mid = [primal_outs[i] for i in extra_primal_out_indices]
            jvp_params = dict(eqn.params)
            if jvp_extra_params:
                jvp_params.update(jvp_extra_params)
            eqn2 = eqn.replace(
                primitive=jvp_prim,
                invars=[*prim_ins, *extra_mid, *kept_out, *tang_ins],
                outvars=tangent_outs,
                params=jvp_params,
            )
            res = [
                v for v, inst in zip(eqn.invars, inst_in)
                if not inst and isinstance(v, Var)
            ]
            res.extend(extra_mid)
            res.extend(kept_out)
            unks_out = [False] * n_primal_outs + [True] * len(tangent_outs)
            inst_out = [False] * n_primal_outs + [True] * len(tangent_outs)
            return eqn1, eqn2, unks_out, inst_out, res

        register_val_jvp_pe(val_jvp_prim, _pe_custom_rule)

    def _make_batcher(prim, opt_indices: tuple[int, ...] = ()):
        """Generic vmap batcher: flattens `(V, B, *trailing)` -> `(V*B, *trailing)` into one FFI call."""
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
                odims = []
                for r in res:
                    if r.shape == (0,):
                        outs.append(r)
                        odims.append(None)
                    else:
                        outs.append(r.reshape(vmap_size, b_inner, *r.shape[1:]))
                        odims.append(0)
                return tuple(outs), tuple(odims)
            return res.reshape(vmap_size, b_inner, *res.shape[1:]), 0

        return _batcher

    def _register_model_ffi(
        prim,
        target_base: str,
        *,
        drop_indices: tuple[int, ...] = (),
        has_dt: bool = False,
        opt_indices: tuple[int, ...] = (),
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
                if has_dt:
                    attrs["dt"] = float(extra["dt"])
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
        batching.primitive_batchers[prim] = _make_batcher(prim, opt_indices=opt_indices)

    def _register_stateless_ffi(prim, target_base: str, *, drop_indices: tuple[int, ...] = (), extra_keys: tuple[str, ...] = ()):
        drop_set = frozenset(drop_indices)

        def _make_rule(platform: str):
            def _rule(ctx, *operands, **params):
                kept_ops = tuple(op for i, op in enumerate(operands) if i not in drop_set)
                kept_avals = (
                    None
                    if not drop_set
                    else tuple(a for i, a in enumerate(ctx.avals_in) if i not in drop_set)
                )
                attrs = {k: params[k] for k in extra_keys}
                return ffi_lower_stateless(
                    target_base,
                    ctx,
                    kept_ops,
                    platform=platform,
                    avals_in=kept_avals,
                    extra_attrs=attrs,
                )

            return _rule

        prim.def_impl(partial(xla.apply_primitive, prim))
        mlir.register_lowering(prim, _make_rule("cpu"), platform="cpu")
        mlir.register_lowering(prim, _make_rule("cuda"), platform="cuda")
        batching.primitive_batchers[prim] = _make_batcher(prim)

    def _register_zeros_prim(prim, out_dim_fn):
        def _rule(ctx, *operands, **params):
            batch = ctx.avals_in[0].shape[0]
            dtype = ctx.avals_in[0].dtype
            dim = out_dim_fn(**params)
            return mlir.lower_fun(
                lambda *_a: jnp.zeros((batch, dim), dtype=dtype), multiple_results=False
            )(ctx, *operands)

        prim.def_impl(partial(xla.apply_primitive, prim))
        mlir.register_lowering(prim, _rule)
        batching.primitive_batchers[prim] = _make_batcher(prim)

    def _register_zero_jvp(prim):
        def _zero_jvp(primals, _tangents, **params):
            out = prim.bind(*primals, **params)
            if prim.multiple_results:
                return out, tuple(_zero_like(o) for o in out)
            return out, _zero_like(out)

        ad.primitive_jvps[prim] = _zero_jvp

    # ==========================================================================================
    # 1. MANIFOLD PRIMITIVES
    # ==========================================================================================

    # manifold_unary_p: (in) -> (out), primal value only (non-differentiated)
    manifold_unary_p = jcore.Primitive("articulus_manifold_unary")

    def _m_unary_ae(x, *, group: int, op: int):
        V, _, _, _ = _GROUP_DIMS[group]
        dtype_suffix(x.dtype)
        return ShapedArray((x.shape[0], V), x.dtype)

    manifold_unary_p.def_abstract_eval(_m_unary_ae)
    _register_stateless_ffi(manifold_unary_p, "articulus.manifold_unary", extra_keys=("group", "op"))
    _register_zero_jvp(manifold_unary_p)

    # manifold_unary_jvp_p: (in, din) -> (dout) [linear in din]
    manifold_unary_jvp_p = jcore.Primitive("articulus_manifold_unary_jvp")

    def _m_unary_jvp_ae(x, dx, *, group: int, op: int):
        _, D, _, _ = _GROUP_DIMS[group]
        dtype_suffix(x.dtype)
        return ShapedArray((x.shape[0], D), x.dtype)

    manifold_unary_jvp_p.def_abstract_eval(_m_unary_jvp_ae)
    _register_stateless_ffi(
        manifold_unary_jvp_p, "articulus.manifold_unary_jvp", extra_keys=("group", "op")
    )

    # manifold_unary_vjp_p: (in, bar) -> (in_bar)
    manifold_unary_vjp_p = jcore.Primitive("articulus_manifold_unary_vjp")

    def _m_unary_vjp_ae(x, bar, *, group: int, op: int):
        _, D, _, Z = _GROUP_DIMS[group]
        dtype_suffix(x.dtype)
        out_dim = Z if op == 1 else D
        return ShapedArray((x.shape[0], out_dim), x.dtype)

    manifold_unary_vjp_p.def_abstract_eval(_m_unary_vjp_ae)
    _register_stateless_ffi(
        manifold_unary_vjp_p, "articulus.manifold_unary_vjp", extra_keys=("group", "op")
    )

    def _m_unary_jvp_transpose(ct, x, dx, *, group: int, op: int):
        if not ad.is_undefined_primal(dx):
            return (None, None)
        if _is_zero(ct):
            return (None, ad.Zero(dx.aval))
        return (None, manifold_unary_vjp_p.bind(x, ct, group=group, op=op))

    ad.primitive_transposes[manifold_unary_jvp_p] = _m_unary_jvp_transpose

    # manifold_decode_car_p: (z) -> (zeros (B, D)), carries JVP/VJP for exp (op=0) & gram_schmidt (op=1)
    manifold_decode_car_p = jcore.Primitive("articulus_manifold_decode_car")
    manifold_decode_car_p.def_abstract_eval(
        lambda z, *, group, op: ShapedArray((z.shape[0], _GROUP_DIMS[group][1]), z.dtype)
    )
    _register_zeros_prim(manifold_decode_car_p, lambda group, op: _GROUP_DIMS[group][1])

    def _m_decode_car_jvp(primals, tangents, *, group: int, op: int):
        (z,) = primals
        (dz,) = tangents
        out = manifold_decode_car_p.bind(z, group=group, op=op)
        if _is_zero(dz):
            return out, _zero_like(out)
        return out, manifold_unary_jvp_p.bind(z, dz, group=group, op=op)

    ad.primitive_jvps[manifold_decode_car_p] = _m_decode_car_jvp

    # manifold_inverse_car_p: (val, car) -> (zeros (B, D))
    manifold_inverse_car_p = jcore.Primitive("articulus_manifold_inverse_car")
    manifold_inverse_car_p.def_abstract_eval(
        lambda v, c, *, group: ShapedArray((v.shape[0], _GROUP_DIMS[group][1]), v.dtype)
    )
    _register_zeros_prim(manifold_inverse_car_p, lambda group: _GROUP_DIMS[group][1])

    def _m_inverse_car_jvp(primals, tangents, *, group: int):
        v, c = primals
        _dv, dc = tangents
        out = manifold_inverse_car_p.bind(v, c, group=group)
        if _is_zero(dc):
            return out, _zero_like(out)
        return out, manifold_unary_jvp_p.bind(v, dc, group=group, op=2)

    ad.primitive_jvps[manifold_inverse_car_p] = _m_inverse_car_jvp

    # manifold_binary_p: (a, b) -> (out), primal value only for compose (op=0)
    manifold_binary_p = jcore.Primitive("articulus_manifold_binary")

    def _m_binary_ae(a, b, *, group: int, op: int):
        V, D, P, _ = _GROUP_DIMS[group]
        dtype_suffix(a.dtype)
        out_dim = V if op == 0 else (P if op == 1 else D)
        return ShapedArray((a.shape[0], out_dim), a.dtype)

    manifold_binary_p.def_abstract_eval(_m_binary_ae)
    _register_stateless_ffi(manifold_binary_p, "articulus.manifold_binary", extra_keys=("group", "op"))
    _register_zero_jvp(manifold_binary_p)

    # manifold_compose_jvp_p: (b_val, da, db) -> (dc)
    manifold_compose_jvp_p = jcore.Primitive("articulus_manifold_compose_jvp")
    manifold_compose_jvp_p.def_abstract_eval(
        lambda b, da, db, *, group: ShapedArray((b.shape[0], _GROUP_DIMS[group][1]), b.dtype)
    )
    _register_stateless_ffi(manifold_compose_jvp_p, "articulus.manifold_compose_jvp", extra_keys=("group",))

    manifold_compose_vjp_p = jcore.Primitive("articulus_manifold_compose_vjp")
    manifold_compose_vjp_p.multiple_results = True
    manifold_compose_vjp_p.def_abstract_eval(
        lambda b, cbar, *, group: (
            ShapedArray((b.shape[0], _GROUP_DIMS[group][1]), b.dtype),
            ShapedArray((b.shape[0], _GROUP_DIMS[group][1]), b.dtype),
        )
    )
    _register_stateless_ffi(manifold_compose_vjp_p, "articulus.manifold_compose_vjp", extra_keys=("group",))

    def _m_compose_jvp_transpose(ct, b, da, db, *, group: int):
        if _is_zero(ct):
            return (
                None,
                ad.Zero(da.aval) if ad.is_undefined_primal(da) else None,
                ad.Zero(db.aval) if ad.is_undefined_primal(db) else None,
            )
        a_bar, b_bar = manifold_compose_vjp_p.bind(b, ct, group=group)
        return (
            None,
            a_bar if ad.is_undefined_primal(da) else None,
            b_bar if ad.is_undefined_primal(db) else None,
        )

    ad.primitive_transposes[manifold_compose_jvp_p] = _m_compose_jvp_transpose

    # manifold_compose_car_p: (b_val, a_car, b_car) -> (zeros (B, D))
    manifold_compose_car_p = jcore.Primitive("articulus_manifold_compose_car")
    manifold_compose_car_p.def_abstract_eval(
        lambda bv, ac, bc, *, group: ShapedArray((bv.shape[0], _GROUP_DIMS[group][1]), bv.dtype)
    )
    _register_zeros_prim(manifold_compose_car_p, lambda group: _GROUP_DIMS[group][1])

    def _m_compose_car_jvp(primals, tangents, *, group: int):
        bv, ac, bc = primals
        _dbv, dac, dbc = tangents
        out = manifold_compose_car_p.bind(bv, ac, bc, group=group)
        if _is_zero(dac) and _is_zero(dbc):
            return out, _zero_like(out)
        return out, manifold_compose_jvp_p.bind(
            bv, _materialize_tangent(dac, ac), _materialize_tangent(dbc, bc), group=group
        )

    ad.primitive_jvps[manifold_compose_car_p] = _m_compose_car_jvp

    # manifold_binary_jvp_p / manifold_binary_vjp_p for act (op=1) and log (op=2)
    manifold_binary_jvp_p = jcore.Primitive("articulus_manifold_binary_jvp")
    manifold_binary_jvp_p.def_abstract_eval(
        lambda a, b, da, db, *, group, op: ShapedArray(
            (a.shape[0], _GROUP_DIMS[group][2] if op == 1 else _GROUP_DIMS[group][1]), a.dtype
        )
    )
    _register_stateless_ffi(
        manifold_binary_jvp_p, "articulus.manifold_binary_jvp", extra_keys=("group", "op")
    )

    manifold_binary_vjp_p = jcore.Primitive("articulus_manifold_binary_vjp")
    manifold_binary_vjp_p.multiple_results = True
    manifold_binary_vjp_p.def_abstract_eval(
        lambda a, b, bar, *, group, op: (
            ShapedArray((a.shape[0], _GROUP_DIMS[group][1]), a.dtype),
            ShapedArray(
                (a.shape[0], _GROUP_DIMS[group][2] if op == 1 else _GROUP_DIMS[group][1]), a.dtype
            ),
        )
    )
    _register_stateless_ffi(
        manifold_binary_vjp_p, "articulus.manifold_binary_vjp", extra_keys=("group", "op")
    )

    def _m_binary_jvp_transpose(ct, a, b, da, db, *, group: int, op: int):
        if _is_zero(ct):
            return (
                None,
                None,
                ad.Zero(da.aval) if ad.is_undefined_primal(da) else None,
                ad.Zero(db.aval) if ad.is_undefined_primal(db) else None,
            )
        a_bar, b_bar = manifold_binary_vjp_p.bind(a, b, ct, group=group, op=op)
        return (
            None,
            None,
            a_bar if ad.is_undefined_primal(da) else None,
            b_bar if ad.is_undefined_primal(db) else None,
        )

    ad.primitive_transposes[manifold_binary_jvp_p] = _m_binary_jvp_transpose

    # manifold_act_p: (pose_val, pose_car, pt) -> (out_pt)
    manifold_act_p = jcore.Primitive("articulus_manifold_act")
    manifold_act_p.def_abstract_eval(
        lambda pv, pc, pt, *, group: ShapedArray((pv.shape[0], _GROUP_DIMS[group][2]), pv.dtype)
    )
    manifold_act_p.def_impl(partial(xla.apply_primitive, manifold_act_p))
    for _plat in ("cpu", "cuda"):
        def _make_act_rule(platform: str):
            def _rule(ctx, pv, pc, pt, *, group: int):
                return ffi_lower_stateless(
                    "articulus.manifold_binary",
                    ctx,
                    (pv, pt),
                    platform=platform,
                    avals_in=(ctx.avals_in[0], ctx.avals_in[2]),
                    extra_attrs={"group": group, "op": 1},
                )
            return _rule
        mlir.register_lowering(manifold_act_p, _make_act_rule(_plat), platform=_plat)
    batching.primitive_batchers[manifold_act_p] = _make_batcher(manifold_act_p)

    def _m_act_jvp(primals, tangents, *, group: int):
        pv, pc, pt = primals
        _dpv, dpc, dpt = tangents
        out = manifold_act_p.bind(pv, pc, pt, group=group)
        if _is_zero(dpc) and _is_zero(dpt):
            return out, _zero_like(out)
        return out, manifold_binary_jvp_p.bind(
            pv, pt, _materialize_tangent(dpc, pc), _materialize_tangent(dpt, pt), group=group, op=1
        )

    ad.primitive_jvps[manifold_act_p] = _m_act_jvp

    # manifold_log_p: (p_val, p_car, q_val, q_car) -> (r)
    manifold_log_p = jcore.Primitive("articulus_manifold_log")
    manifold_log_p.def_abstract_eval(
        lambda pv, pc, qv, qc, *, group: ShapedArray((pv.shape[0], _GROUP_DIMS[group][1]), pv.dtype)
    )
    manifold_log_p.def_impl(partial(xla.apply_primitive, manifold_log_p))
    for _plat in ("cpu", "cuda"):
        def _make_log_rule(platform: str):
            def _rule(ctx, pv, pc, qv, qc, *, group: int):
                return ffi_lower_stateless(
                    "articulus.manifold_binary",
                    ctx,
                    (pv, qv),
                    platform=platform,
                    avals_in=(ctx.avals_in[0], ctx.avals_in[2]),
                    extra_attrs={"group": group, "op": 2},
                )
            return _rule
        mlir.register_lowering(manifold_log_p, _make_log_rule(_plat), platform=_plat)
    batching.primitive_batchers[manifold_log_p] = _make_batcher(manifold_log_p)

    def _m_log_jvp(primals, tangents, *, group: int):
        pv, pc, qv, qc = primals
        _dpv, dpc, _dqv, dqc = tangents
        out = manifold_log_p.bind(pv, pc, qv, qc, group=group)
        if _is_zero(dpc) and _is_zero(dqc):
            return out, _zero_like(out)
        return out, manifold_binary_jvp_p.bind(
            pv, qv, _materialize_tangent(dpc, pc), _materialize_tangent(dqc, qc), group=group, op=2
        )

    ad.primitive_jvps[manifold_log_p] = _m_log_jvp

    # ==========================================================================================
    # 2. CORE DYNAMICS PRIMITIVES
    # ==========================================================================================

    # ---- forward_velocities_p: (q_val, v) -> (body_vel (B, nb, 6)) [helper for ext_bar] ------
    forward_velocities_p = jcore.Primitive("articulus_forward_velocities")
    forward_velocities_p.def_abstract_eval(
        lambda q, v, *, model_ref, threads: ShapedArray(
            (q.shape[0], model_ref.num_bodies, 6), q.dtype
        )
    )
    _register_model_ffi(forward_velocities_p, "articulus.forward_velocities")

    # ---- rnea --------------------------------------------------------------------------------
    # rnea_p: (q_val, q_car, v, a, ext) -> (tau)
    rnea_p = jcore.Primitive("articulus_rnea")
    rnea_p.def_abstract_eval(
        lambda qv, qc, v, a, ext, *, model_ref, threads: ShapedArray((qv.shape[0], model_ref.nv), qv.dtype)
    )
    _register_model_ffi(rnea_p, "articulus.rnea", drop_indices=(1,), opt_indices=(4,))

    # rnea_keep_p: (q_val, q_car, v, a, ext) -> (tau, kept)
    rnea_keep_p = jcore.Primitive("articulus_rnea_keep")
    rnea_keep_p.multiple_results = True
    rnea_keep_p.def_abstract_eval(
        lambda qv, qc, v, a, ext, *, model_ref, threads: (
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], 30 * model_ref.num_bodies), qv.dtype),
        )
    )
    _register_model_ffi(rnea_keep_p, "articulus.rnea_keep", drop_indices=(1,), opt_indices=(4,))

    # rnea_jvp_p: (q_val, v, a, ext, kept, dq, dv, da, dext) -> (dtau)
    # Note: kept (index 4) is a residual for transpose (rnea_vjp_kept_p) and dropped in FFI lowering.
    rnea_jvp_p = jcore.Primitive("articulus_rnea_jvp")
    rnea_jvp_p.def_abstract_eval(
        lambda q, v, a, ext, kept, dq, dv, da, dext, *, model_ref, threads: ShapedArray(
            (q.shape[0], model_ref.nv), q.dtype
        )
    )
    _register_model_ffi(rnea_jvp_p, "articulus.rnea_jvp", drop_indices=(4,), opt_indices=(3, 8))

    # rnea_vjp_p: (q_val, v, a, ext, tau_bar) -> (q_bar, v_bar, a_bar)
    rnea_vjp_p = jcore.Primitive("articulus_rnea_vjp")
    rnea_vjp_p.multiple_results = True
    rnea_vjp_p.def_abstract_eval(
        lambda q, v, a, ext, tb, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(rnea_vjp_p, "articulus.rnea_vjp", opt_indices=(3,))

    # rnea_vjp_kept_p: (q_val, v, a, ext, kept, tau_bar) -> (q_bar, v_bar, a_bar)
    rnea_vjp_kept_p = jcore.Primitive("articulus_rnea_vjp_kept")
    rnea_vjp_kept_p.multiple_results = True
    rnea_vjp_kept_p.def_abstract_eval(
        lambda q, v, a, ext, kept, tb, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(rnea_vjp_kept_p, "articulus.rnea_vjp_kept", opt_indices=(3,))
    _rnea_vjp_kept_default_batcher = _make_batcher(rnea_vjp_kept_p, opt_indices=(3,))
    _rnea_vjp_default_batcher = _make_batcher(rnea_vjp_p, opt_indices=(3,))

    def _rnea_vjp_kept_batcher(vals, bdims, **params):
        if bdims[4] is None:
            return _rnea_vjp_default_batcher(vals[:4] + vals[5:], bdims[:4] + bdims[5:], **params)
        return _rnea_vjp_kept_default_batcher(vals, bdims, **params)

    batching.primitive_batchers[rnea_vjp_kept_p] = _rnea_vjp_kept_batcher

    rnea_val_jvp_p = jcore.Primitive("articulus_rnea_val_jvp")
    rnea_val_jvp_p.multiple_results = True
    rnea_val_jvp_p.def_abstract_eval(
        lambda q, v, a, ext, dq, dv, da, dext, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(rnea_val_jvp_p, "articulus.rnea_val_jvp", opt_indices=(3, 7))
    _register_val_jvp_rules(
        rnea_val_jvp_p,
        rnea_keep_p,
        rnea_jvp_p,
        n_primals=4,
        n_primal_outs=1,
        kept_aval_fn=lambda q_av, p: ShapedArray((q_av.shape[0], 30 * p["model_ref"].num_bodies), q_av.dtype),
        opt_indices=(3, 7),
    )

    def _rnea_jvp(primals, tangents, *, model_ref: ModelRef, threads: int):
        qv, qc, v, a, ext = primals
        _dqv, dqc, dv, da, dext = tangents
        has_ext = ext.shape != (0,)
        if _is_zero(dqc) and _is_zero(dv) and _is_zero(da) and (not has_ext or _is_zero(dext)):
            tau = rnea_p.bind(qv, qc, v, a, ext, model_ref=model_ref, threads=threads)
            return tau, _zero_like(tau)
        dext_in = _materialize_tangent(dext, ext) if has_ext else ext
        if _can_fuse_jvp((qv, v, a, ext), (dqc, dv, da, dext)):
            return rnea_val_jvp_p.bind(
                qv, v, a, ext,
                _materialize_tangent(dqc, qc),
                _materialize_tangent(dv, v),
                _materialize_tangent(da, a),
                dext_in,
                model_ref=model_ref,
                threads=threads,
            )
        tau, kept = rnea_keep_p.bind(qv, qc, v, a, ext, model_ref=model_ref, threads=threads)
        dtau = rnea_jvp_p.bind(
            qv,
            v,
            a,
            ext,
            kept,
            _materialize_tangent(dqc, qc),
            _materialize_tangent(dv, v),
            _materialize_tangent(da, a),
            dext_in,
            model_ref=model_ref,
            threads=threads,
        )
        return tau, dtau

    def _rnea_jvp_transpose(ct, q, v, a, ext, kept, dq, dv, da, dext, *, model_ref: ModelRef, threads: int):
        if _is_zero(ct):
            return (
                None, None, None, None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                ad.Zero(da.aval) if ad.is_undefined_primal(da) else None,
                ad.Zero(dext.aval) if ad.is_undefined_primal(dext) else None,
            )
        q_bar, v_bar, a_bar = rnea_vjp_kept_p.bind(
            q, v, a, ext, kept, ct, model_ref=model_ref, threads=threads
        )
        ext_bar = None
        if ad.is_undefined_primal(dext):
            ext_bar = -forward_velocities_p.bind(q, ct, model_ref=model_ref, threads=threads)
        return (
            None, None, None, None, None,
            q_bar if ad.is_undefined_primal(dq) else None,
            v_bar if ad.is_undefined_primal(dv) else None,
            a_bar if ad.is_undefined_primal(da) else None,
            ext_bar,
        )

    ad.primitive_jvps[rnea_p] = _rnea_jvp
    ad.primitive_transposes[rnea_jvp_p] = _rnea_jvp_transpose

    # ---- aba ---------------------------------------------------------------------------------
    aba_p = jcore.Primitive("articulus_aba")
    aba_p.def_abstract_eval(
        lambda qv, qc, v, tau, ext, *, model_ref, threads: ShapedArray((qv.shape[0], model_ref.nv), qv.dtype)
    )
    _register_model_ffi(aba_p, "articulus.aba", drop_indices=(1,), opt_indices=(4,))

    aba_keep_p = jcore.Primitive("articulus_aba_keep")
    aba_keep_p.multiple_results = True
    aba_keep_p.def_abstract_eval(
        lambda qv, qc, v, tau, ext, *, model_ref, threads: (
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.aba_kept_stride), qv.dtype),
        )
    )
    _register_model_ffi(aba_keep_p, "articulus.aba_keep", drop_indices=(1,), opt_indices=(4,))

    aba_jvp_p = jcore.Primitive("articulus_aba_jvp")
    aba_jvp_p.def_abstract_eval(
        lambda q, v, tau, ext, kept, dq, dv, dtau, dext, *, model_ref, threads: ShapedArray(
            (q.shape[0], model_ref.nv), q.dtype
        )
    )
    _register_model_ffi(aba_jvp_p, "articulus.aba_jvp", drop_indices=(4,), opt_indices=(3, 8))

    aba_vjp_p = jcore.Primitive("articulus_aba_vjp")
    aba_vjp_p.multiple_results = True
    aba_vjp_p.def_abstract_eval(
        lambda q, v, tau, ext, ab, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(aba_vjp_p, "articulus.aba_vjp", opt_indices=(3,))

    aba_vjp_kept_p = jcore.Primitive("articulus_aba_vjp_kept")
    aba_vjp_kept_p.multiple_results = True
    aba_vjp_kept_p.def_abstract_eval(
        lambda q, v, tau, ext, kept, ab, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(aba_vjp_kept_p, "articulus.aba_vjp_kept", opt_indices=(3,))
    _aba_vjp_kept_default_batcher = _make_batcher(aba_vjp_kept_p, opt_indices=(3,))
    _aba_vjp_default_batcher = _make_batcher(aba_vjp_p, opt_indices=(3,))

    def _aba_vjp_kept_batcher(vals, bdims, **params):
        if bdims[4] is None:
            return _aba_vjp_default_batcher(vals[:4] + vals[5:], bdims[:4] + bdims[5:], **params)
        return _aba_vjp_kept_default_batcher(vals, bdims, **params)

    batching.primitive_batchers[aba_vjp_kept_p] = _aba_vjp_kept_batcher

    aba_val_jvp_p = jcore.Primitive("articulus_aba_val_jvp")
    aba_val_jvp_p.multiple_results = True
    aba_val_jvp_p.def_abstract_eval(
        lambda q, v, tau, ext, dq, dv, dtau, dext, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(aba_val_jvp_p, "articulus.aba_val_jvp", opt_indices=(3, 7))
    _register_val_jvp_rules(
        aba_val_jvp_p,
        aba_keep_p,
        aba_jvp_p,
        n_primals=4,
        n_primal_outs=1,
        kept_aval_fn=lambda q_av, p: ShapedArray((q_av.shape[0], p["model_ref"].aba_kept_stride), q_av.dtype),
        opt_indices=(3, 7),
    )

    def _aba_jvp(primals, tangents, *, model_ref: ModelRef, threads: int):
        qv, qc, v, tau, ext = primals
        _dqv, dqc, dv, dtau, dext = tangents
        has_ext = ext.shape != (0,)
        if _is_zero(dqc) and _is_zero(dv) and _is_zero(dtau) and (not has_ext or _is_zero(dext)):
            a = aba_p.bind(qv, qc, v, tau, ext, model_ref=model_ref, threads=threads)
            return a, _zero_like(a)
        dext_in = _materialize_tangent(dext, ext) if has_ext else ext
        if _can_fuse_jvp((qv, v, tau, ext), (dqc, dv, dtau, dext)):
            return aba_val_jvp_p.bind(
                qv, v, tau, ext,
                _materialize_tangent(dqc, qc),
                _materialize_tangent(dv, v),
                _materialize_tangent(dtau, tau),
                dext_in,
                model_ref=model_ref,
                threads=threads,
            )
        a, kept = aba_keep_p.bind(qv, qc, v, tau, ext, model_ref=model_ref, threads=threads)
        da = aba_jvp_p.bind(
            qv,
            v,
            tau,
            ext,
            kept,
            _materialize_tangent(dqc, qc),
            _materialize_tangent(dv, v),
            _materialize_tangent(dtau, tau),
            dext_in,
            model_ref=model_ref,
            threads=threads,
        )
        return a, da

    def _aba_jvp_transpose(ct, q, v, tau, ext, kept, dq, dv, dtau, dext, *, model_ref: ModelRef, threads: int):
        if _is_zero(ct):
            return (
                None, None, None, None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                ad.Zero(dtau.aval) if ad.is_undefined_primal(dtau) else None,
                ad.Zero(dext.aval) if ad.is_undefined_primal(dext) else None,
            )
        q_bar, v_bar, tau_bar = aba_vjp_kept_p.bind(
            q, v, tau, ext, kept, ct, model_ref=model_ref, threads=threads
        )
        ext_bar = None
        if ad.is_undefined_primal(dext):
            ext_bar = forward_velocities_p.bind(q, tau_bar, model_ref=model_ref, threads=threads)
        return (
            None, None, None, None, None,
            q_bar if ad.is_undefined_primal(dq) else None,
            v_bar if ad.is_undefined_primal(dv) else None,
            tau_bar if ad.is_undefined_primal(dtau) else None,
            ext_bar,
        )

    ad.primitive_jvps[aba_p] = _aba_jvp
    ad.primitive_transposes[aba_jvp_p] = _aba_jvp_transpose

    # ---- mass_matvec -------------------------------------------------------------------------
    mass_matvec_p = jcore.Primitive("articulus_mass_matvec")
    mass_matvec_p.def_abstract_eval(
        lambda qv, qc, x, *, model_ref, threads: ShapedArray((qv.shape[0], model_ref.nv), qv.dtype)
    )
    _register_model_ffi(mass_matvec_p, "articulus.mass_matvec", drop_indices=(1,))

    mass_matvec_jvp_p = jcore.Primitive("articulus_mass_matvec_jvp")
    mass_matvec_jvp_p.def_abstract_eval(
        lambda q, x, dq, dx, *, model_ref, threads: ShapedArray((q.shape[0], model_ref.nv), q.dtype)
    )
    _register_model_ffi(mass_matvec_jvp_p, "articulus.mass_matvec_jvp")

    mass_matvec_vjp_p = jcore.Primitive("articulus_mass_matvec_vjp")
    mass_matvec_vjp_p.multiple_results = True
    mass_matvec_vjp_p.def_abstract_eval(
        lambda q, x, yb, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(mass_matvec_vjp_p, "articulus.mass_matvec_vjp")

    mass_matvec_val_jvp_p = jcore.Primitive("articulus_mass_matvec_val_jvp")
    mass_matvec_val_jvp_p.multiple_results = True
    mass_matvec_val_jvp_p.def_abstract_eval(
        lambda q, x, dq, dx, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(mass_matvec_val_jvp_p, "articulus.mass_matvec_val_jvp")
    _register_val_jvp_rules(
        mass_matvec_val_jvp_p,
        mass_matvec_p,
        mass_matvec_jvp_p,
        n_primals=2,
        n_primal_outs=1,
    )

    def _mmv_jvp(primals, tangents, *, model_ref: ModelRef, threads: int):
        qv, qc, x = primals
        _dqv, dqc, dx = tangents
        if _is_zero(dqc) and _is_zero(dx):
            y = mass_matvec_p.bind(qv, qc, x, model_ref=model_ref, threads=threads)
            return y, _zero_like(y)
        if _can_fuse_jvp((qv, x), (dqc, dx)):
            return mass_matvec_val_jvp_p.bind(
                qv, x, _materialize_tangent(dqc, qc), _materialize_tangent(dx, x),
                model_ref=model_ref, threads=threads,
            )
        y = mass_matvec_p.bind(qv, qc, x, model_ref=model_ref, threads=threads)
        dy = mass_matvec_jvp_p.bind(
            qv, x, _materialize_tangent(dqc, qc), _materialize_tangent(dx, x),
            model_ref=model_ref, threads=threads,
        )
        return y, dy

    def _mmv_jvp_transpose(ct, q, x, dq, dx, *, model_ref: ModelRef, threads: int):
        if _is_zero(ct):
            return (
                None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dx.aval) if ad.is_undefined_primal(dx) else None,
            )
        q_bar, x_bar = mass_matvec_vjp_p.bind(q, x, ct, model_ref=model_ref, threads=threads)
        return (
            None, None,
            q_bar if ad.is_undefined_primal(dq) else None,
            x_bar if ad.is_undefined_primal(dx) else None,
        )

    ad.primitive_jvps[mass_matvec_p] = _mmv_jvp
    ad.primitive_transposes[mass_matvec_jvp_p] = _mmv_jvp_transpose

    # ---- crba (primal via CRBA FFI, JVP/VJP via mass_matvec_jvp_p/mass_matvec_vjp_p) ---------
    crba_p = jcore.Primitive("articulus_crba")
    crba_p.def_abstract_eval(
        lambda qv, qc, *, model_ref, threads: ShapedArray(
            (qv.shape[0], model_ref.nv, model_ref.nv), qv.dtype
        )
    )
    _register_model_ffi(crba_p, "articulus.crba", drop_indices=(1,))

    def _crba_jvp(primals, tangents, *, model_ref: ModelRef, threads: int):
        qv, qc = primals
        _dqv, dqc = tangents
        if _is_zero(dqc):
            M = crba_p.bind(qv, qc, model_ref=model_ref, threads=threads)
            return M, _zero_like(M)
        B = qv.shape[0]
        nv = model_ref.nv
        dtype = qv.dtype
        # Column j of (M, dM) is (M(q) e_j, d(M(q) e_j)) = mass_matvec_val_jvp(q, e_j, dq, 0)
        q_rep = jnp.broadcast_to(qv[None, :, :], (nv, B, model_ref.nq)).reshape(nv * B, model_ref.nq)
        eye = jnp.broadcast_to(jnp.eye(nv, dtype=dtype)[:, None, :], (nv, B, nv)).reshape(nv * B, nv)
        dq_rep = jnp.broadcast_to(dqc[None, :, :], (nv, B, nv)).reshape(nv * B, nv)
        dx_zero = jnp.zeros((nv * B, nv), dtype=dtype)
        if _can_fuse_jvp((qv,), (dqc,)):
            m_cols, dm_cols = mass_matvec_val_jvp_p.bind(
                q_rep, eye, dq_rep, dx_zero, model_ref=model_ref, threads=threads
            )
            M = m_cols.reshape(nv, B, nv).transpose(1, 2, 0)
            dM = dm_cols.reshape(nv, B, nv).transpose(1, 2, 0)
            return M, dM
        M = crba_p.bind(qv, qc, model_ref=model_ref, threads=threads)
        cols = mass_matvec_jvp_p.bind(
            q_rep, eye, dq_rep, dx_zero, model_ref=model_ref, threads=threads
        )
        dM = cols.reshape(nv, B, nv).transpose(1, 2, 0)
        return M, dM

    ad.primitive_jvps[crba_p] = _crba_jvp

    # ---- inverse_mass_matrix (primal via Minv FFI, JVP/VJP via inverse_mass_matvec) ----------
    inverse_mass_matrix_p = jcore.Primitive("articulus_inverse_mass_matrix")
    inverse_mass_matrix_p.def_abstract_eval(
        lambda qv, qc, *, model_ref, threads: ShapedArray(
            (qv.shape[0], model_ref.nv, model_ref.nv), qv.dtype
        )
    )
    _register_model_ffi(inverse_mass_matrix_p, "articulus.inverse_mass_matrix", drop_indices=(1,))

    def _minv_jvp(primals, tangents, *, model_ref: ModelRef, threads: int):
        qv, qc = primals
        _dqv, dqc = tangents
        if _is_zero(dqc):
            Minv = inverse_mass_matrix_p.bind(qv, qc, model_ref=model_ref, threads=threads)
            return Minv, _zero_like(Minv)
        B = qv.shape[0]
        nv = model_ref.nv
        dtype = qv.dtype
        q_rep = jnp.broadcast_to(qv[None, :, :], (nv, B, model_ref.nq)).reshape(nv * B, model_ref.nq)
        eye = jnp.broadcast_to(jnp.eye(nv, dtype=dtype)[:, None, :], (nv, B, nv)).reshape(nv * B, nv)
        dq_rep = jnp.broadcast_to(dqc[None, :, :], (nv, B, nv)).reshape(nv * B, nv)
        dx_zero = jnp.zeros((nv * B, nv), dtype=dtype)
        if _can_fuse_jvp((qv,), (dqc,)):
            z_cols, dz_cols = inverse_mass_matvec_val_jvp_p.bind(
                q_rep, eye, dq_rep, dx_zero, model_ref=model_ref, threads=threads
            )
            Minv = z_cols.reshape(nv, B, nv).transpose(1, 2, 0)
            dMinv = dz_cols.reshape(nv, B, nv).transpose(1, 2, 0)
            return Minv, dMinv
        Minv = inverse_mass_matrix_p.bind(qv, qc, model_ref=model_ref, threads=threads)
        cols = inverse_mass_matvec_jvp_p.bind(
            q_rep, eye, jnp.empty((0,), dtype=dtype), dq_rep, dx_zero,
            model_ref=model_ref, threads=threads,
        )
        dMinv = cols.reshape(nv, B, nv).transpose(1, 2, 0)
        return Minv, dMinv

    ad.primitive_jvps[inverse_mass_matrix_p] = _minv_jvp

    # ---- inverse_mass_matvec -----------------------------------------------------------------
    inverse_mass_matvec_p = jcore.Primitive("articulus_inverse_mass_matvec")
    inverse_mass_matvec_p.def_abstract_eval(
        lambda qv, qc, x, *, model_ref, threads: ShapedArray((qv.shape[0], model_ref.nv), qv.dtype)
    )
    _register_model_ffi(inverse_mass_matvec_p, "articulus.inverse_mass_matvec", drop_indices=(1,))

    inverse_mass_matvec_keep_p = jcore.Primitive("articulus_inverse_mass_matvec_keep")
    inverse_mass_matvec_keep_p.multiple_results = True
    inverse_mass_matvec_keep_p.def_abstract_eval(
        lambda qv, qc, x, *, model_ref, threads: (
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.aba_kept_stride), qv.dtype),
        )
    )
    _register_model_ffi(
        inverse_mass_matvec_keep_p, "articulus.inverse_mass_matvec_keep", drop_indices=(1,)
    )

    inverse_mass_matvec_jvp_p = jcore.Primitive("articulus_inverse_mass_matvec_jvp")
    inverse_mass_matvec_jvp_p.def_abstract_eval(
        lambda q, x, kept, dq, dx, *, model_ref, threads: ShapedArray((q.shape[0], model_ref.nv), q.dtype)
    )
    _register_model_ffi(
        inverse_mass_matvec_jvp_p,
        "articulus.inverse_mass_matvec_jvp",
        drop_indices=(2,),
        opt_indices=(2,),
    )

    inverse_mass_matvec_vjp_p = jcore.Primitive("articulus_inverse_mass_matvec_vjp")
    inverse_mass_matvec_vjp_p.multiple_results = True
    inverse_mass_matvec_vjp_p.def_abstract_eval(
        lambda q, x, zb, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(inverse_mass_matvec_vjp_p, "articulus.inverse_mass_matvec_vjp")

    inverse_mass_matvec_vjp_kept_p = jcore.Primitive("articulus_inverse_mass_matvec_vjp_kept")
    inverse_mass_matvec_vjp_kept_p.multiple_results = True
    inverse_mass_matvec_vjp_kept_p.def_abstract_eval(
        lambda q, x, kept, zb, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(inverse_mass_matvec_vjp_kept_p, "articulus.inverse_mass_matvec_vjp_kept")
    _immv_vjp_kept_default_batcher = _make_batcher(inverse_mass_matvec_vjp_kept_p)
    _immv_vjp_default_batcher = _make_batcher(inverse_mass_matvec_vjp_p)

    def _immv_vjp_kept_batcher(vals, bdims, **params):
        if bdims[2] is None:
            return _immv_vjp_default_batcher(vals[:2] + vals[3:], bdims[:2] + bdims[3:], **params)
        return _immv_vjp_kept_default_batcher(vals, bdims, **params)

    batching.primitive_batchers[inverse_mass_matvec_vjp_kept_p] = _immv_vjp_kept_batcher

    inverse_mass_matvec_val_jvp_p = jcore.Primitive("articulus_inverse_mass_matvec_val_jvp")
    inverse_mass_matvec_val_jvp_p.multiple_results = True
    inverse_mass_matvec_val_jvp_p.def_abstract_eval(
        lambda q, x, dq, dx, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(inverse_mass_matvec_val_jvp_p, "articulus.inverse_mass_matvec_val_jvp")
    _register_val_jvp_rules(
        inverse_mass_matvec_val_jvp_p,
        inverse_mass_matvec_keep_p,
        inverse_mass_matvec_jvp_p,
        n_primals=2,
        n_primal_outs=1,
        kept_aval_fn=lambda q_av, p: ShapedArray((q_av.shape[0], p["model_ref"].aba_kept_stride), q_av.dtype),
    )

    def _immv_jvp(primals, tangents, *, model_ref: ModelRef, threads: int):
        qv, qc, x = primals
        _dqv, dqc, dx = tangents
        if _is_zero(dqc) and _is_zero(dx):
            z = inverse_mass_matvec_p.bind(qv, qc, x, model_ref=model_ref, threads=threads)
            return z, _zero_like(z)
        if _can_fuse_jvp((qv, x), (dqc, dx)):
            return inverse_mass_matvec_val_jvp_p.bind(
                qv, x, _materialize_tangent(dqc, qc), _materialize_tangent(dx, x),
                model_ref=model_ref, threads=threads,
            )
        z, kept = inverse_mass_matvec_keep_p.bind(qv, qc, x, model_ref=model_ref, threads=threads)
        dz = inverse_mass_matvec_jvp_p.bind(
            qv, x, kept, _materialize_tangent(dqc, qc), _materialize_tangent(dx, x),
            model_ref=model_ref, threads=threads,
        )
        return z, dz

    def _immv_jvp_transpose(ct, q, x, kept, dq, dx, *, model_ref: ModelRef, threads: int):
        if _is_zero(ct):
            return (
                None, None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dx.aval) if ad.is_undefined_primal(dx) else None,
            )
        if kept.shape == (0,):
            q_bar, x_bar = inverse_mass_matvec_vjp_p.bind(
                q, x, ct, model_ref=model_ref, threads=threads
            )
        else:
            q_bar, x_bar = inverse_mass_matvec_vjp_kept_p.bind(
                q, x, kept, ct, model_ref=model_ref, threads=threads
            )
        return (
            None, None, None,
            q_bar if ad.is_undefined_primal(dq) else None,
            x_bar if ad.is_undefined_primal(dx) else None,
        )

    ad.primitive_jvps[inverse_mass_matvec_p] = _immv_jvp
    ad.primitive_transposes[inverse_mass_matvec_jvp_p] = _immv_jvp_transpose

    # ---- step --------------------------------------------------------------------------------
    # step_p: (q_val, q_car, v, tau, ext) -> (q_next_val, q_next_car, v_next)
    step_p = jcore.Primitive("articulus_step")
    step_p.multiple_results = True
    step_p.def_abstract_eval(
        lambda qv, qc, v, tau, ext, *, model_ref, threads, dt: (
            ShapedArray((qv.shape[0], model_ref.nq), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
        )
    )

    def _make_step_carrier_fn(model_ref: ModelRef):
        segments = model_ref.layout.segments

        def _build(q_next_val):
            parts = []
            for m_kind, q_off, nq_s, _v_off, nv_s in segments:
                if m_kind is None:
                    parts.append(q_next_val[:, q_off : q_off + nq_s])
                else:
                    parts.append(jnp.zeros((q_next_val.shape[0], nv_s), dtype=q_next_val.dtype))
            return parts[0] if len(parts) == 1 else concat_last(parts)

        return _build

    def _make_step_lowering(platform: str):
        def _rule(ctx, qv, qc, v, tau, ext, *, model_ref: ModelRef, threads: int, dt: float):
            av_in = (ctx.avals_in[0], ctx.avals_in[2], ctx.avals_in[3], ctx.avals_in[4])
            av_out = (ctx.avals_out[0], ctx.avals_out[2])
            qn_val, vn = ffi_lower(
                "articulus.step",
                ctx,
                (qv, v, tau, ext),
                platform=platform,
                model_ref=model_ref,
                avals_in=av_in,
                avals_out=av_out,
                extra_attrs={"threads": threads, "dt": float(dt)},
            )
            if not model_ref.layout.requires_configuration:
                qn_car = qn_val
            else:
                car_ctx = ctx.replace(avals_in=[ctx.avals_out[0]], avals_out=[ctx.avals_out[1]])
                (qn_car,) = mlir.lower_fun(
                    _make_step_carrier_fn(model_ref), multiple_results=False
                )(car_ctx, qn_val)
            return (qn_val, qn_car, vn)

        return _rule

    step_p.def_impl(partial(xla.apply_primitive, step_p))
    mlir.register_lowering(step_p, _make_step_lowering("cpu"), platform="cpu")
    mlir.register_lowering(step_p, _make_step_lowering("cuda"), platform="cuda")
    batching.primitive_batchers[step_p] = _make_batcher(step_p, opt_indices=(4,))

    # step_keep_p: (q_val, q_car, v, tau, ext) -> (q_next_val, q_next_car, v_next, kept)
    # Used inside _step_jvp so CUDA step_vjp reuses the forward ABA factorization without recomputing ABA.
    step_keep_p = jcore.Primitive("articulus_step_keep")
    step_keep_p.multiple_results = True
    step_keep_p.def_abstract_eval(
        lambda qv, qc, v, tau, ext, *, model_ref, threads, dt: (
            ShapedArray((qv.shape[0], model_ref.nq), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.aba_kept_stride), qv.dtype),
        )
    )

    def _make_step_keep_lowering(platform: str):
        def _rule(ctx, qv, qc, v, tau, ext, *, model_ref: ModelRef, threads: int, dt: float):
            av_in = (ctx.avals_in[0], ctx.avals_in[2], ctx.avals_in[3], ctx.avals_in[4])
            av_out = (ctx.avals_out[0], ctx.avals_out[2], ctx.avals_out[3])
            qn_val, vn, kept = ffi_lower(
                "articulus.step_keep",
                ctx,
                (qv, v, tau, ext),
                platform=platform,
                model_ref=model_ref,
                avals_in=av_in,
                avals_out=av_out,
                extra_attrs={"threads": threads, "dt": float(dt)},
            )
            if not model_ref.layout.requires_configuration:
                qn_car = qn_val
            else:
                car_ctx = ctx.replace(avals_in=[ctx.avals_out[0]], avals_out=[ctx.avals_out[1]])
                (qn_car,) = mlir.lower_fun(
                    _make_step_carrier_fn(model_ref), multiple_results=False
                )(car_ctx, qn_val)
            return (qn_val, qn_car, vn, kept)

        return _rule

    step_keep_p.def_impl(partial(xla.apply_primitive, step_keep_p))
    mlir.register_lowering(step_keep_p, _make_step_keep_lowering("cpu"), platform="cpu")
    mlir.register_lowering(step_keep_p, _make_step_keep_lowering("cuda"), platform="cuda")
    batching.primitive_batchers[step_keep_p] = _make_batcher(step_keep_p, opt_indices=(4,))

    # step_jvp_p: (q_val, v, tau, ext, v_next, kept, dq, dv, dtau, dext) -> (dq_next, dv_next)
    # Note: v_next (index 4) and kept (index 5) are residuals for transpose (step_vjp_kept_p)
    # and dropped in FFI lowering!
    step_jvp_p = jcore.Primitive("articulus_step_jvp")
    step_jvp_p.multiple_results = True
    step_jvp_p.def_abstract_eval(
        lambda q, v, tau, ext, vn, kept, dq, dv, dtau, dext, *, model_ref, threads, dt: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(
        step_jvp_p, "articulus.step_jvp", drop_indices=(4, 5), has_dt=True, opt_indices=(3, 9)
    )

    # step_vjp_p: (q_val, v, tau, ext, v_next, q_next_bar, v_next_bar) -> (q_bar, v_bar, tau_bar)
    step_vjp_p = jcore.Primitive("articulus_step_vjp")
    step_vjp_p.multiple_results = True
    step_vjp_p.def_abstract_eval(
        lambda q, v, tau, ext, vn, qnb, vnb, *, model_ref, threads, dt: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(step_vjp_p, "articulus.step_vjp", has_dt=True, opt_indices=(3,))

    # step_vjp_kept_p: (q_val, v, tau, ext, v_next, kept, q_next_bar, v_next_bar) -> (q_bar, v_bar, tau_bar)
    step_vjp_kept_p = jcore.Primitive("articulus_step_vjp_kept")
    step_vjp_kept_p.multiple_results = True
    step_vjp_kept_p.def_abstract_eval(
        lambda q, v, tau, ext, vn, kept, qnb, vnb, *, model_ref, threads, dt: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(step_vjp_kept_p, "articulus.step_vjp_kept", has_dt=True, opt_indices=(3,))

    _step_vjp_kept_default_batcher = _make_batcher(step_vjp_kept_p, opt_indices=(3,))
    _step_vjp_default_batcher = _make_batcher(step_vjp_p, opt_indices=(3,))

    def _step_vjp_kept_batcher(vals, bdims, **params):
        if bdims[5] is None:
            # Primal `kept` is unbatched across this vmap (e.g. jacrev over cotangents):
            # kept factors are laid out for the unbatched primal batch size, not vmap_size * B.
            return _step_vjp_default_batcher(vals[:5] + vals[6:], bdims[:5] + bdims[6:], **params)
        return _step_vjp_kept_default_batcher(vals, bdims, **params)

    batching.primitive_batchers[step_vjp_kept_p] = _step_vjp_kept_batcher

    step_val_jvp_p = jcore.Primitive("articulus_step_val_jvp")
    step_val_jvp_p.multiple_results = True
    step_val_jvp_p.def_abstract_eval(
        lambda q, v, tau, ext, dq, dv, dtau, dext, *, model_ref, threads, dt: (
            ShapedArray((q.shape[0], model_ref.nq), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )

    def _make_step_val_jvp_lowering(platform: str):
        def _rule(ctx, q, v, tau, ext, dq, dv, dtau, dext, *, model_ref: ModelRef, threads: int, dt: float):
            av_out = (ctx.avals_out[0], ctx.avals_out[2], ctx.avals_out[3], ctx.avals_out[4])
            qn_val, vn, dqn, dvn = ffi_lower(
                "articulus.step_val_jvp",
                ctx,
                (q, v, tau, ext, dq, dv, dtau, dext),
                platform=platform,
                model_ref=model_ref,
                avals_out=av_out,
                extra_attrs={"threads": threads, "dt": float(dt)},
            )
            if not model_ref.layout.requires_configuration:
                qn_car = qn_val
            else:
                car_ctx = ctx.replace(avals_in=[ctx.avals_out[0]], avals_out=[ctx.avals_out[1]])
                (qn_car,) = mlir.lower_fun(
                    _make_step_carrier_fn(model_ref), multiple_results=False
                )(car_ctx, qn_val)
            return (qn_val, qn_car, vn, dqn, dvn)

        return _rule

    step_val_jvp_p.def_impl(partial(xla.apply_primitive, step_val_jvp_p))
    mlir.register_lowering(step_val_jvp_p, _make_step_val_jvp_lowering("cpu"), platform="cpu")
    mlir.register_lowering(step_val_jvp_p, _make_step_val_jvp_lowering("cuda"), platform="cuda")
    _register_val_jvp_rules(
        step_val_jvp_p,
        step_keep_p,
        step_jvp_p,
        n_primals=4,
        n_primal_outs=3,
        kept_aval_fn=lambda q_av, p: ShapedArray((q_av.shape[0], p["model_ref"].aba_kept_stride), q_av.dtype),
        opt_indices=(3, 7),
        extra_primal_out_indices=(2,),
    )

    def _step_jvp(primals, tangents, *, model_ref: ModelRef, threads: int, dt: float):
        qv, qc, v, tau, ext = primals
        _dqv, dqc, dv, dtau, dext = tangents
        has_ext = ext.shape != (0,)
        if _is_zero(dqc) and _is_zero(dv) and _is_zero(dtau) and (not has_ext or _is_zero(dext)):
            qn_val, qn_car, vn = step_p.bind(
                qv, qc, v, tau, ext, model_ref=model_ref, threads=threads, dt=dt
            )
            return (qn_val, qn_car, vn), (
                _zero_like(qn_val),
                _zero_like(qn_car),
                _zero_like(vn),
            )
        dext_in = _materialize_tangent(dext, ext) if has_ext else ext
        if _can_fuse_jvp((qv, v, tau, ext), (dqc, dv, dtau, dext)):
            qn_val, qn_car, vn, dqn, dvn = step_val_jvp_p.bind(
                qv, v, tau, ext,
                _materialize_tangent(dqc, qc),
                _materialize_tangent(dv, v),
                _materialize_tangent(dtau, tau),
                dext_in,
                model_ref=model_ref,
                threads=threads,
                dt=dt,
            )
            return (qn_val, qn_car, vn), (_zero_like(qn_val), dqn, dvn)
        qn_val, qn_car, vn, kept = step_keep_p.bind(
            qv, qc, v, tau, ext, model_ref=model_ref, threads=threads, dt=dt
        )
        dqn, dvn = step_jvp_p.bind(
            qv,
            v,
            tau,
            ext,
            vn,
            kept,
            _materialize_tangent(dqc, qc),
            _materialize_tangent(dv, v),
            _materialize_tangent(dtau, tau),
            dext_in,
            model_ref=model_ref,
            threads=threads,
            dt=dt,
        )
        return (qn_val, qn_car, vn), (_zero_like(qn_val), dqn, dvn)

    def _step_jvp_transpose(
        cts, q, v, tau, ext, vn, kept, dq, dv, dtau, dext, *, model_ref: ModelRef, threads: int, dt: float
    ):
        qn_bar, vn_bar = cts
        if _is_zero(qn_bar) and _is_zero(vn_bar):
            return (
                None, None, None, None, None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
                ad.Zero(dtau.aval) if ad.is_undefined_primal(dtau) else None,
                ad.Zero(dext.aval) if ad.is_undefined_primal(dext) else None,
            )
        nv_aval = ShapedArray((q.shape[0], model_ref.nv), q.dtype)
        q_bar, v_bar, tau_bar = step_vjp_kept_p.bind(
            q,
            v,
            tau,
            ext,
            vn,
            kept,
            _materialize_ct(qn_bar, nv_aval),
            _materialize_ct(vn_bar, nv_aval),
            model_ref=model_ref,
            threads=threads,
            dt=dt,
        )
        ext_bar = None
        if ad.is_undefined_primal(dext):
            ext_bar = forward_velocities_p.bind(q, tau_bar, model_ref=model_ref, threads=threads)
        return (
            None, None, None, None, None, None,
            q_bar if ad.is_undefined_primal(dq) else None,
            v_bar if ad.is_undefined_primal(dv) else None,
            tau_bar if ad.is_undefined_primal(dtau) else None,
            ext_bar,
        )

    ad.primitive_jvps[step_p] = _step_jvp
    ad.primitive_transposes[step_jvp_p] = _step_jvp_transpose

    # ---- nonlinear_effects -------------------------------------------------------------------
    nonlinear_effects_p = jcore.Primitive("articulus_nonlinear_effects")
    nonlinear_effects_p.def_abstract_eval(
        lambda qv, qc, v, *, model_ref, threads: ShapedArray((qv.shape[0], model_ref.nv), qv.dtype)
    )
    _register_model_ffi(nonlinear_effects_p, "articulus.nonlinear_effects", drop_indices=(1,))

    nonlinear_effects_keep_p = jcore.Primitive("articulus_nonlinear_effects_keep")
    nonlinear_effects_keep_p.multiple_results = True
    nonlinear_effects_keep_p.def_abstract_eval(
        lambda qv, qc, v, *, model_ref, threads: (
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], 30 * model_ref.num_bodies), qv.dtype),
        )
    )
    _register_model_ffi(nonlinear_effects_keep_p, "articulus.nonlinear_effects_keep", drop_indices=(1,))

    nonlinear_effects_jvp_p = jcore.Primitive("articulus_nonlinear_effects_jvp")
    nonlinear_effects_jvp_p.def_abstract_eval(
        lambda q, v, kept, dq, dv, *, model_ref, threads: ShapedArray((q.shape[0], model_ref.nv), q.dtype)
    )
    _register_model_ffi(
        nonlinear_effects_jvp_p,
        "articulus.nonlinear_effects_jvp",
        drop_indices=(2,),
        opt_indices=(2,),
    )

    nonlinear_effects_vjp_p = jcore.Primitive("articulus_nonlinear_effects_vjp")
    nonlinear_effects_vjp_p.multiple_results = True
    nonlinear_effects_vjp_p.def_abstract_eval(
        lambda q, v, hb, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(nonlinear_effects_vjp_p, "articulus.nonlinear_effects_vjp")

    nonlinear_effects_vjp_kept_p = jcore.Primitive("articulus_nonlinear_effects_vjp_kept")
    nonlinear_effects_vjp_kept_p.multiple_results = True
    nonlinear_effects_vjp_kept_p.def_abstract_eval(
        lambda q, v, kept, hb, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(nonlinear_effects_vjp_kept_p, "articulus.nonlinear_effects_vjp_kept")
    _nl_vjp_kept_default = _make_batcher(nonlinear_effects_vjp_kept_p)
    _nl_vjp_default = _make_batcher(nonlinear_effects_vjp_p)

    def _nl_vjp_kept_batcher(vals, bdims, **params):
        if bdims[2] is None:
            return _nl_vjp_default(vals[:2] + vals[3:], bdims[:2] + bdims[3:], **params)
        return _nl_vjp_kept_default(vals, bdims, **params)

    batching.primitive_batchers[nonlinear_effects_vjp_kept_p] = _nl_vjp_kept_batcher

    nonlinear_effects_val_jvp_p = jcore.Primitive("articulus_nonlinear_effects_val_jvp")
    nonlinear_effects_val_jvp_p.multiple_results = True
    nonlinear_effects_val_jvp_p.def_abstract_eval(
        lambda q, v, dq, dv, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(nonlinear_effects_val_jvp_p, "articulus.nonlinear_effects_val_jvp")
    _register_val_jvp_rules(
        nonlinear_effects_val_jvp_p,
        nonlinear_effects_keep_p,
        nonlinear_effects_jvp_p,
        n_primals=2,
        n_primal_outs=1,
        kept_aval_fn=lambda q_av, p: ShapedArray((q_av.shape[0], 30 * p["model_ref"].num_bodies), q_av.dtype),
    )

    def _nl_jvp(primals, tangents, *, model_ref: ModelRef, threads: int):
        qv, qc, v = primals
        _dqv, dqc, dv = tangents
        if _is_zero(dqc) and _is_zero(dv):
            h = nonlinear_effects_p.bind(qv, qc, v, model_ref=model_ref, threads=threads)
            return h, _zero_like(h)
        if _can_fuse_jvp((qv, v), (dqc, dv)):
            return nonlinear_effects_val_jvp_p.bind(
                qv, v, _materialize_tangent(dqc, qc), _materialize_tangent(dv, v),
                model_ref=model_ref, threads=threads,
            )
        h, kept = nonlinear_effects_keep_p.bind(qv, qc, v, model_ref=model_ref, threads=threads)
        dh = nonlinear_effects_jvp_p.bind(
            qv, v, kept, _materialize_tangent(dqc, qc), _materialize_tangent(dv, v),
            model_ref=model_ref, threads=threads,
        )
        return h, dh

    def _nl_jvp_transpose(ct, q, v, kept, dq, dv, *, model_ref: ModelRef, threads: int):
        if _is_zero(ct):
            return (
                None, None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
            )
        if kept.shape == (0,):
            q_bar, v_bar = nonlinear_effects_vjp_p.bind(q, v, ct, model_ref=model_ref, threads=threads)
        else:
            q_bar, v_bar = nonlinear_effects_vjp_kept_p.bind(
                q, v, kept, ct, model_ref=model_ref, threads=threads
            )
        return (
            None, None, None,
            q_bar if ad.is_undefined_primal(dq) else None,
            v_bar if ad.is_undefined_primal(dv) else None,
        )

    ad.primitive_jvps[nonlinear_effects_p] = _nl_jvp
    ad.primitive_transposes[nonlinear_effects_jvp_p] = _nl_jvp_transpose

    # ---- generalized_gravity -----------------------------------------------------------------
    generalized_gravity_p = jcore.Primitive("articulus_generalized_gravity")
    generalized_gravity_p.def_abstract_eval(
        lambda qv, qc, *, model_ref, threads: ShapedArray((qv.shape[0], model_ref.nv), qv.dtype)
    )
    _register_model_ffi(generalized_gravity_p, "articulus.generalized_gravity", drop_indices=(1,))

    generalized_gravity_keep_p = jcore.Primitive("articulus_generalized_gravity_keep")
    generalized_gravity_keep_p.multiple_results = True
    generalized_gravity_keep_p.def_abstract_eval(
        lambda qv, qc, *, model_ref, threads: (
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], 30 * model_ref.num_bodies), qv.dtype),
        )
    )
    _register_model_ffi(
        generalized_gravity_keep_p, "articulus.generalized_gravity_keep", drop_indices=(1,)
    )

    generalized_gravity_jvp_p = jcore.Primitive("articulus_generalized_gravity_jvp")
    generalized_gravity_jvp_p.def_abstract_eval(
        lambda q, kept, dq, *, model_ref, threads: ShapedArray((q.shape[0], model_ref.nv), q.dtype)
    )
    _register_model_ffi(
        generalized_gravity_jvp_p,
        "articulus.generalized_gravity_jvp",
        drop_indices=(1,),
        opt_indices=(1,),
    )

    generalized_gravity_vjp_p = jcore.Primitive("articulus_generalized_gravity_vjp")
    generalized_gravity_vjp_p.def_abstract_eval(
        lambda q, gb, *, model_ref, threads: ShapedArray((q.shape[0], model_ref.nv), q.dtype)
    )
    _register_model_ffi(generalized_gravity_vjp_p, "articulus.generalized_gravity_vjp")

    generalized_gravity_vjp_kept_p = jcore.Primitive("articulus_generalized_gravity_vjp_kept")
    generalized_gravity_vjp_kept_p.def_abstract_eval(
        lambda q, kept, gb, *, model_ref, threads: ShapedArray((q.shape[0], model_ref.nv), q.dtype)
    )
    _register_model_ffi(generalized_gravity_vjp_kept_p, "articulus.generalized_gravity_vjp_kept")
    _gg_vjp_kept_default = _make_batcher(generalized_gravity_vjp_kept_p)
    _gg_vjp_default = _make_batcher(generalized_gravity_vjp_p)

    def _gg_vjp_kept_batcher(vals, bdims, **params):
        if bdims[1] is None:
            return _gg_vjp_default((vals[0], vals[2]), (bdims[0], bdims[2]), **params)
        return _gg_vjp_kept_default(vals, bdims, **params)

    batching.primitive_batchers[generalized_gravity_vjp_kept_p] = _gg_vjp_kept_batcher

    generalized_gravity_val_jvp_p = jcore.Primitive("articulus_generalized_gravity_val_jvp")
    generalized_gravity_val_jvp_p.multiple_results = True
    generalized_gravity_val_jvp_p.def_abstract_eval(
        lambda q, dq, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(generalized_gravity_val_jvp_p, "articulus.generalized_gravity_val_jvp")
    _register_val_jvp_rules(
        generalized_gravity_val_jvp_p,
        generalized_gravity_keep_p,
        generalized_gravity_jvp_p,
        n_primals=1,
        n_primal_outs=1,
        kept_aval_fn=lambda q_av, p: ShapedArray((q_av.shape[0], 30 * p["model_ref"].num_bodies), q_av.dtype),
    )

    def _gg_jvp(primals, tangents, *, model_ref: ModelRef, threads: int):
        qv, qc = primals
        _dqv, dqc = tangents
        if _is_zero(dqc):
            g = generalized_gravity_p.bind(qv, qc, model_ref=model_ref, threads=threads)
            return g, _zero_like(g)
        if _can_fuse_jvp((qv,), (dqc,)):
            return generalized_gravity_val_jvp_p.bind(qv, dqc, model_ref=model_ref, threads=threads)
        g, kept = generalized_gravity_keep_p.bind(qv, qc, model_ref=model_ref, threads=threads)
        dg = generalized_gravity_jvp_p.bind(qv, kept, dqc, model_ref=model_ref, threads=threads)
        return g, dg

    def _gg_jvp_transpose(ct, q, kept, dq, *, model_ref: ModelRef, threads: int):
        if not ad.is_undefined_primal(dq):
            return (None, None, None)
        if _is_zero(ct):
            return (None, None, ad.Zero(dq.aval))
        if kept.shape == (0,):
            qb = generalized_gravity_vjp_p.bind(q, ct, model_ref=model_ref, threads=threads)
        else:
            qb = generalized_gravity_vjp_kept_p.bind(
                q, kept, ct, model_ref=model_ref, threads=threads
            )
        return (None, None, qb)

    ad.primitive_jvps[generalized_gravity_p] = _gg_jvp
    ad.primitive_transposes[generalized_gravity_jvp_p] = _gg_jvp_transpose

    # ---- coriolis_matrix ---------------------------------------------------------------------
    coriolis_matrix_p = jcore.Primitive("articulus_coriolis_matrix")
    coriolis_matrix_p.def_abstract_eval(
        lambda qv, qc, v, *, model_ref, threads: ShapedArray(
            (qv.shape[0], model_ref.nv, model_ref.nv), qv.dtype
        )
    )
    _register_model_ffi(coriolis_matrix_p, "articulus.coriolis_matrix", drop_indices=(1,))

    coriolis_matrix_jvp_p = jcore.Primitive("articulus_coriolis_matrix_jvp")
    coriolis_matrix_jvp_p.def_abstract_eval(
        lambda q, v, dq, dv, *, model_ref, threads: ShapedArray(
            (q.shape[0], model_ref.nv, model_ref.nv), q.dtype
        )
    )
    _register_model_ffi(coriolis_matrix_jvp_p, "articulus.coriolis_matrix_jvp")

    coriolis_matrix_vjp_p = jcore.Primitive("articulus_coriolis_matrix_vjp")
    coriolis_matrix_vjp_p.multiple_results = True
    coriolis_matrix_vjp_p.def_abstract_eval(
        lambda q, v, cb, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(coriolis_matrix_vjp_p, "articulus.coriolis_matrix_vjp")

    coriolis_matrix_val_jvp_p = jcore.Primitive("articulus_coriolis_matrix_val_jvp")
    coriolis_matrix_val_jvp_p.multiple_results = True
    coriolis_matrix_val_jvp_p.def_abstract_eval(
        lambda q, v, dq, dv, *, model_ref, threads: (
            ShapedArray((q.shape[0], model_ref.nv, model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv, model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(coriolis_matrix_val_jvp_p, "articulus.coriolis_matrix_val_jvp")
    _register_val_jvp_rules(
        coriolis_matrix_val_jvp_p,
        coriolis_matrix_p,
        coriolis_matrix_jvp_p,
        n_primals=2,
        n_primal_outs=1,
    )

    def _cmat_jvp(primals, tangents, *, model_ref: ModelRef, threads: int):
        qv, qc, v = primals
        _dqv, dqc, dv = tangents
        if _is_zero(dqc) and _is_zero(dv):
            C = coriolis_matrix_p.bind(qv, qc, v, model_ref=model_ref, threads=threads)
            return C, _zero_like(C)
        if _can_fuse_jvp((qv, v), (dqc, dv)):
            return coriolis_matrix_val_jvp_p.bind(
                qv, v, _materialize_tangent(dqc, qc), _materialize_tangent(dv, v),
                model_ref=model_ref, threads=threads,
            )
        C = coriolis_matrix_p.bind(qv, qc, v, model_ref=model_ref, threads=threads)
        dC = coriolis_matrix_jvp_p.bind(
            qv, v, _materialize_tangent(dqc, qc), _materialize_tangent(dv, v),
            model_ref=model_ref, threads=threads,
        )
        return C, dC

    def _cmat_jvp_transpose(ct, q, v, dq, dv, *, model_ref: ModelRef, threads: int):
        if _is_zero(ct):
            return (
                None, None,
                ad.Zero(dq.aval) if ad.is_undefined_primal(dq) else None,
                ad.Zero(dv.aval) if ad.is_undefined_primal(dv) else None,
            )
        q_bar, v_bar = coriolis_matrix_vjp_p.bind(q, v, ct, model_ref=model_ref, threads=threads)
        return (
            None, None,
            q_bar if ad.is_undefined_primal(dq) else None,
            v_bar if ad.is_undefined_primal(dv) else None,
        )

    ad.primitive_jvps[coriolis_matrix_p] = _cmat_jvp
    ad.primitive_transposes[coriolis_matrix_jvp_p] = _cmat_jvp_transpose

    # ---- coriolis_matvec & coriolis_transpose_matvec -----------------------------------------
    def _make_coriolis_mv_family(name: str, target: str):
        p = jcore.Primitive(f"articulus_{name}")
        p.def_abstract_eval(
            lambda qv, qc, v, x, *, model_ref, threads: ShapedArray((qv.shape[0], model_ref.nv), qv.dtype)
        )
        _register_model_ffi(p, f"articulus.{target}", drop_indices=(1,))

        p_jvp = jcore.Primitive(f"articulus_{name}_jvp")
        p_jvp.def_abstract_eval(
            lambda q, v, x, dq, dv, dx, *, model_ref, threads: ShapedArray(
                (q.shape[0], model_ref.nv), q.dtype
            )
        )
        _register_model_ffi(p_jvp, f"articulus.{target}_jvp")

        p_vjp = jcore.Primitive(f"articulus_{name}_vjp")
        p_vjp.multiple_results = True
        p_vjp.def_abstract_eval(
            lambda q, v, x, yb, *, model_ref, threads: (
                ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            )
        )
        _register_model_ffi(p_vjp, f"articulus.{target}_vjp")

        p_val_jvp = jcore.Primitive(f"articulus_{name}_val_jvp")
        p_val_jvp.multiple_results = True
        p_val_jvp.def_abstract_eval(
            lambda q, v, x, dq, dv, dx, *, model_ref, threads: (
                ShapedArray((q.shape[0], model_ref.nv), q.dtype),
                ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            )
        )
        _register_model_ffi(p_val_jvp, f"articulus.{target}_val_jvp")
        _register_val_jvp_rules(
            p_val_jvp,
            p,
            p_jvp,
            n_primals=3,
            n_primal_outs=1,
        )

        def _jvp(primals, tangents, *, model_ref: ModelRef, threads: int):
            qv, qc, v, x = primals
            _dqv, dqc, dv, dx = tangents
            if _is_zero(dqc) and _is_zero(dv) and _is_zero(dx):
                y = p.bind(qv, qc, v, x, model_ref=model_ref, threads=threads)
                return y, _zero_like(y)
            if _can_fuse_jvp((qv, v, x), (dqc, dv, dx)):
                return p_val_jvp.bind(
                    qv, v, x,
                    _materialize_tangent(dqc, qc),
                    _materialize_tangent(dv, v),
                    _materialize_tangent(dx, x),
                    model_ref=model_ref,
                    threads=threads,
                )
            y = p.bind(qv, qc, v, x, model_ref=model_ref, threads=threads)
            dy = p_jvp.bind(
                qv,
                v,
                x,
                _materialize_tangent(dqc, qc),
                _materialize_tangent(dv, v),
                _materialize_tangent(dx, x),
                model_ref=model_ref,
                threads=threads,
            )
            return y, dy

        def _transpose(ct, q, v, x, dq, dv, dx, *, model_ref: ModelRef, threads: int):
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

    coriolis_matvec_p, coriolis_matvec_jvp_p, coriolis_matvec_vjp_p = _make_coriolis_mv_family(
        "coriolis_matvec", "coriolis_matvec"
    )
    (
        coriolis_transpose_matvec_p,
        coriolis_transpose_matvec_jvp_p,
        coriolis_transpose_matvec_vjp_p,
    ) = _make_coriolis_mv_family("coriolis_transpose_matvec", "coriolis_transpose_matvec")

    # ---- potential_energy & kinetic_energy ---------------------------------------------------
    potential_energy_p = jcore.Primitive("articulus_potential_energy")
    potential_energy_p.def_abstract_eval(
        lambda qv, qc, *, model_ref, threads: ShapedArray((qv.shape[0],), qv.dtype)
    )
    _register_model_ffi(potential_energy_p, "articulus.potential_energy", drop_indices=(1,))

    potential_energy_grad_p = jcore.Primitive("articulus_potential_energy_grad")
    potential_energy_grad_p.multiple_results = True
    potential_energy_grad_p.def_abstract_eval(
        lambda q, *, model_ref, threads: (
            ShapedArray((q.shape[0],), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(potential_energy_grad_p, "articulus.potential_energy_grad")

    def _pe_jvp(primals, tangents, *, model_ref: ModelRef, threads: int):
        qv, qc = primals
        _dqv, dqc = tangents
        if _is_zero(dqc):
            e = potential_energy_p.bind(qv, qc, model_ref=model_ref, threads=threads)
            return e, _zero_like(e)
        e, grad_q = potential_energy_grad_p.bind(qv, model_ref=model_ref, threads=threads)
        return e, jnp.sum(grad_q * dqc, axis=-1)

    ad.primitive_jvps[potential_energy_p] = _pe_jvp

    kinetic_energy_p = jcore.Primitive("articulus_kinetic_energy")
    kinetic_energy_p.def_abstract_eval(
        lambda qv, qc, v, *, model_ref, threads: ShapedArray((qv.shape[0],), qv.dtype)
    )
    _register_model_ffi(kinetic_energy_p, "articulus.kinetic_energy", drop_indices=(1,))

    kinetic_energy_grad_p = jcore.Primitive("articulus_kinetic_energy_grad")
    kinetic_energy_grad_p.multiple_results = True
    kinetic_energy_grad_p.def_abstract_eval(
        lambda q, v, *, model_ref, threads: (
            ShapedArray((q.shape[0],), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
            ShapedArray((q.shape[0], model_ref.nv), q.dtype),
        )
    )
    _register_model_ffi(kinetic_energy_grad_p, "articulus.kinetic_energy_grad")

    def _ke_jvp(primals, tangents, *, model_ref: ModelRef, threads: int):
        qv, qc, v = primals
        _dqv, dqc, dv = tangents
        if _is_zero(dqc) and _is_zero(dv):
            e = kinetic_energy_p.bind(qv, qc, v, model_ref=model_ref, threads=threads)
            return e, _zero_like(e)
        e, grad_q, grad_v = kinetic_energy_grad_p.bind(qv, v, model_ref=model_ref, threads=threads)
        de = None
        if not _is_zero(dqc):
            de = jnp.sum(grad_q * dqc, axis=-1)
        if not _is_zero(dv):
            term = jnp.sum(grad_v * dv, axis=-1)
            de = term if de is None else de + term
        return e, de

    ad.primitive_jvps[kinetic_energy_p] = _ke_jvp

    # ---- Analytical dense derivatives (aba_derivatives & rnea_derivatives) -------------------
    aba_derivatives_p = jcore.Primitive("articulus_aba_derivatives")
    aba_derivatives_p.multiple_results = True
    aba_derivatives_p.def_abstract_eval(
        lambda qv, v, tau, ext, *, model_ref, threads: (
            ShapedArray((qv.shape[0], model_ref.nv, model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv, model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv, model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv), qv.dtype),
        )
    )
    _register_model_ffi(aba_derivatives_p, "articulus.aba_derivatives", opt_indices=(3,))

    rnea_derivatives_p = jcore.Primitive("articulus_rnea_derivatives")
    rnea_derivatives_p.multiple_results = True
    rnea_derivatives_p.def_abstract_eval(
        lambda qv, v, a, ext, *, model_ref, threads, want_mass: (
            ShapedArray((qv.shape[0], model_ref.nv, model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv, model_ref.nv), qv.dtype),
            ShapedArray((qv.shape[0], model_ref.nv, model_ref.nv), qv.dtype)
            if want_mass
            else ShapedArray((0,), qv.dtype),
        )
    )
    _register_model_ffi(rnea_derivatives_p, "articulus.rnea_derivatives", opt_indices=(3,))

    from ._primitives_kinematics import register_kinematics_primitives
    from ._primitives_contacts import register_contacts_primitives

    register_kinematics_primitives(
        rnea_jvp_p=rnea_jvp_p,
        aba_jvp_p=aba_jvp_p,
        step_jvp_p=step_jvp_p,
        make_step_carrier_fn=_make_step_carrier_fn,
    )
    register_contacts_primitives(
        forward_velocities_p=forward_velocities_p,
        make_step_carrier_fn=_make_step_carrier_fn,
    )

    _PRIMITIVES_INITIALIZED = True
