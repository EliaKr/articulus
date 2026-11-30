"""Pinocchio Python bindings (`pinocchio`), CPU double.

Single-threaded (`threads == 1`) runs every row Pinocchio supports (values, dense derivatives,
centroidal quantities, and matvec products via dense derivatives / CRBA / Minv), using
`pin.aba(..., pin.Convention.WORLD)` (faster internal frame, identical output) at `B == 1` and
`pin.rneaInParallel` / `pin.abaInParallel` for `B > 1`. Because Pinocchio's Python bindings hold
the GIL, multi-threaded runs (`threads > 1`) time `RNEA` and `ABA` through Pinocchio's native
OpenMP `rneaInParallel` / `abaInParallel` on a `ModelPool`.

Pinocchio's layout: q = [p, qx qy qz qw, joints], v/a/tau = [linear; angular, joints] in the base
frame, with joints matched to Articulus's by name.
"""

from __future__ import annotations

import numpy as np

from . import Operation
from common import URDFS

GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)


class Adapter:
    def __init__(self, args):
        if args.device != "cpu":
            raise SystemExit("Pinocchio runs on CPU only")
        if args.precision != "double":
            raise SystemExit("Pinocchio Python runs in double precision only")
        import pinocchio as pin

        self.pin, self.args = pin, args

    def supports(self, variant: str) -> bool:
        return not variant.endswith("-mimic")

    def load(self, variant, urdf, floating, model, max_robots):
        pin = self.pin
        path = str(URDFS[urdf])
        pin_model = (pin.buildModelFromUrdf(path, pin.JointModelFreeFlyer()) if floating
                     else pin.buildModelFromUrdf(path))
        pin_model.gravity.linear = GRAVITY
        if pin_model.nq != model.nq or pin_model.nv != model.nv:
            raise RuntimeError(f"{variant}: Pinocchio dimensions ({pin_model.nq}, {pin_model.nv}) "
                               f"differ from Articulus ({model.nq}, {model.nv})")
        return Loaded(self, pin_model, floating, model)


class Loaded:
    def __init__(self, adapter: Adapter, pin_model, floating: bool, model):
        self.adapter, self.pin_model, self.floating = adapter, pin_model, floating
        pin = adapter.pin
        self.data = pin_model.createData()
        self.threads = adapter.args.threads
        self.pool = pin.ModelPool(pin_model, max(self.threads, 1))
        # Build Articulus -> Pinocchio index maps.
        base_q = 7 if floating else 0
        base_v = 6 if floating else 0
        articulus_v = {model.joint_name(body): model.v_index[body]
                       for body in range(1, model.num_bodies) if model.v_index[body] >= base_v}
        pin_joints = list(pin_model.names)[2 if floating else 1:]
        joint_v = [articulus_v[name] for name in pin_joints]
        # q_idx[i] = Articulus q index for Pinocchio q coordinate i.
        self.q_idx = np.array(([4, 5, 6, 1, 2, 3, 0] if floating else [])
                              + [v + (1 if floating else 0) for v in joint_v], dtype=int)
        # v_idx[i] = Articulus v index for Pinocchio v coordinate i.
        self.v_idx = np.array(([3, 4, 5, 0, 1, 2] if floating else []) + joint_v, dtype=int)
        self.inv_v = np.argsort(self.v_idx)
        # Centroidal spatial vector: Articulus [angular(0:3), linear(3:6)],
        # Pinocchio Force/Motion [linear(0:3), angular(3:6)].
        self.spatial_perm = np.array([3, 4, 5, 0, 1, 2], dtype=int)

    def to_pin(self, states):
        q = np.ascontiguousarray(states.q[:, self.q_idx], dtype=np.float64)
        v = np.ascontiguousarray(states.v[:, self.v_idx], dtype=np.float64)
        a = np.ascontiguousarray(states.a[:, self.v_idx], dtype=np.float64)
        tau = np.ascontiguousarray(states.tau[:, self.v_idx], dtype=np.float64)
        d = np.ascontiguousarray(states.direction[:, self.v_idx], dtype=np.float64)
        return q, v, a, tau, d

    def from_pin_vec(self, x: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(x[..., self.inv_v])

    def from_pin_mat(self, x: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(x[..., self.inv_v, :][..., :, self.inv_v])

    def operations(self, states):
        pin = self.adapter.pin
        m, data, pool, threads = self.pin_model, self.data, self.pool, self.threads
        q, v, a, tau, d = self.to_pin(states)
        robots, nv = v.shape
        noop = lambda: None

        # Column-major (dim, B) inputs & outputs for Pinocchio's *InParallel C++ OpenMP API.
        q_f = np.asfortranarray(q.T)
        v_f = np.asfortranarray(v.T)
        a_f = np.asfortranarray(a.T)
        tau_f = np.asfortranarray(tau.T)
        out_f = np.empty((nv, robots), dtype=np.float64, order="F")

        if robots == 1 and threads == 1:
            q0, v0, a0, t0 = q[0], v[0], a[0], tau[0]
            rnea_compute = lambda: pin.rnea(m, data, q0, v0, a0)
            rnea_result = lambda: self.from_pin_vec(pin.rnea(m, data, q0, v0, a0)[None, :])
            aba_compute = lambda: pin.aba(m, data, q0, v0, t0, pin.Convention.WORLD)
            aba_result = lambda: self.from_pin_vec(
                pin.aba(m, data, q0, v0, t0, pin.Convention.WORLD)[None, :])
        else:
            def rnea_compute():
                pin.rneaInParallel(threads, pool, q_f, v_f, a_f, out_f)
                return out_f

            def rnea_result():
                pin.rneaInParallel(threads, pool, q_f, v_f, a_f, out_f)
                return self.from_pin_vec(out_f.T)

            def aba_compute():
                pin.abaInParallel(threads, pool, q_f, v_f, tau_f, out_f)
                return out_f

            def aba_result():
                pin.abaInParallel(threads, pool, q_f, v_f, tau_f, out_f)
                return self.from_pin_vec(out_f.T)

        ops = {
            "RNEA": Operation(rnea_compute, noop, None, rnea_result),
            "ABA": Operation(aba_compute, noop, None, aba_result),
        }
        if threads > 1:
            # Pinocchio's Python bindings only expose OpenMP parallel pools for RNEA and ABA.
            return ops

        out_vec = np.empty((robots, nv), dtype=np.float64)
        out_vec3 = np.empty((robots, 3, nv), dtype=np.float64)
        out_mat = np.empty((robots, nv, nv), dtype=np.float64)
        out_mat2 = np.empty((robots, nv, nv), dtype=np.float64)
        out_mat3 = np.empty((robots, nv, nv), dtype=np.float64)
        out_ag = np.empty((robots, 6, nv), dtype=np.float64)
        out_hg = np.empty((robots, 6), dtype=np.float64)

        from scipy.linalg import blas as sp_blas
        dsymv = sp_blas.dsymv

        def crba():
            for r in range(robots):
                out_mat[r] = pin.crba(m, data, q[r])
            return out_mat

        def crba_res():
            crba()
            full = np.triu(out_mat) + np.swapaxes(np.triu(out_mat, 1), 1, 2)
            return self.from_pin_mat(full)

        def minv():
            for r in range(robots):
                out_mat[r] = pin.computeMinverse(m, data, q[r])
            return out_mat

        def minv_res():
            minv()
            full = np.triu(out_mat) + np.swapaxes(np.triu(out_mat, 1), 1, 2)
            return self.from_pin_mat(full)

        def rnea_deriv():
            for r in range(robots):
                pin.computeRNEADerivatives(m, data, q[r], v[r], a[r])
                out_mat[r] = data.dtau_dq
                out_mat2[r] = data.dtau_dv
                out_mat3[r] = data.M
            return out_mat, out_mat2, out_mat3

        def rnea_deriv_res():
            rnea_deriv()
            return self.from_pin_mat(out_mat)

        def aba_deriv():
            for r in range(robots):
                pin.computeABADerivatives(m, data, q[r], v[r], tau[r])
                out_mat[r] = data.ddq_dq
                out_mat2[r] = data.ddq_dv
                out_mat3[r] = data.Minv
            return out_mat, out_mat2, out_mat3

        def aba_deriv_res():
            aba_deriv()
            return self.from_pin_mat(out_mat)

        def ag():
            for r in range(robots):
                out_ag[r] = pin.computeCentroidalMap(m, data, q[r])
            return out_ag

        def ag_res():
            ag()
            return np.ascontiguousarray(out_ag[:, self.spatial_perm, :][:, :, self.inv_v])

        def cmm():
            for r in range(robots):
                pin.computeCentroidalMomentum(m, data, q[r], v[r])
                out_hg[r] = data.hg.vector
            return out_hg

        def cmm_res():
            cmm()
            return np.ascontiguousarray(out_hg[:, self.spatial_perm])

        def m_matvec():
            for r in range(robots):
                M = pin.crba(m, data, q[r])
                out_vec[r] = dsymv(1.0, M, d[r], lower=0)
            return out_vec

        def minv_matvec():
            for r in range(robots):
                Mi = pin.computeMinverse(m, data, q[r])
                out_vec[r] = dsymv(1.0, Mi, d[r], lower=0)
            return out_vec

        def rnea_jvp():
            for r in range(robots):
                pin.computeRNEADerivatives(m, data, q[r], v[r], a[r])
                out_vec[r] = (data.dtau_dq @ d[r] + data.dtau_dv @ d[r]
                              + dsymv(1.0, data.M, d[r], lower=0))
            return out_vec

        def aba_jvp():
            for r in range(robots):
                pin.computeABADerivatives(m, data, q[r], v[r], tau[r])
                out_vec[r] = data.ddq_dq @ d[r] + data.ddq_dv @ d[r] + data.Minv @ d[r]
            return out_vec

        def rnea_vjp():
            for r in range(robots):
                pin.computeRNEADerivatives(m, data, q[r], v[r], a[r])
                out_vec3[r, 0] = data.dtau_dq.T @ d[r]
                out_vec3[r, 1] = data.dtau_dv.T @ d[r]
                out_vec3[r, 2] = dsymv(1.0, data.M, d[r], lower=0)
            return out_vec3

        def aba_vjp():
            for r in range(robots):
                pin.computeABADerivatives(m, data, q[r], v[r], tau[r])
                out_vec3[r, 0] = data.ddq_dq.T @ d[r]
                out_vec3[r, 1] = data.ddq_dv.T @ d[r]
                out_vec3[r, 2] = data.Minv @ d[r]
            return out_vec3

        ops.update({
            "CRBA": Operation(crba, noop, None, crba_res),
            "Minv": Operation(minv, noop, None, minv_res),
            "RNEA-deriv": Operation(rnea_deriv, noop, None, rnea_deriv_res),
            "ABA-deriv": Operation(aba_deriv, noop, None, aba_deriv_res),
            "AG": Operation(ag, noop, None, ag_res),
            "CMM": Operation(cmm, noop, None, cmm_res),
            "M-matvec": Operation(m_matvec, noop, None, lambda: self.from_pin_vec(m_matvec())),
            "Minv-matvec": Operation(minv_matvec, noop, None,
                                     lambda: self.from_pin_vec(minv_matvec())),
            "RNEA-jvp": Operation(rnea_jvp, noop, None, lambda: self.from_pin_vec(rnea_jvp())),
            "ABA-jvp": Operation(aba_jvp, noop, None, lambda: self.from_pin_vec(aba_jvp())),
            "RNEA-vjp": Operation(rnea_vjp, noop, None,
                                  lambda: self.from_pin_vec(rnea_vjp()[:, 0])),
            "ABA-vjp": Operation(aba_vjp, noop, None,
                                 lambda: self.from_pin_vec(aba_vjp()[:, 0])),
        })
        return ops
