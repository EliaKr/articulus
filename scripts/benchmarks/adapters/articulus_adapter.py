"""Articulus Python bindings (`articulus.batch` / `articulus.cuda`) and PyTorch (`articulus.torch`).

`--library articulus` times Articulus's Python nanobind surface:
- CPU: `articulus.batch` (packed SIMD on `threads` threads) on pre-cast contiguous NumPy arrays.
- CUDA: `articulus.cuda` on a device-resident `Batch` bound to CUDA tensors (`compute`) and
  uploading from pre-cast pinned host NumPy/CUDA buffers + downloading outputs (`end-to-end`).

`--library articulus-torch` times Articulus's PyTorch autograd surface (`articulus.torch`) on CPU
or CUDA (forward values, forward-mode dual JVPs, and reverse-mode `torch.autograd.grad` VJPs).
"""

from __future__ import annotations

import numpy as np

from . import Operation, capture_cuda_graph
from common import import_articulus, load_model


class Adapter:
    def __init__(self, args):
        self.args = args
        self.articulus = import_articulus()
        self.torch_surface = args.library == "articulus-torch"
        self.np_dtype = np.float64 if args.precision == "double" else np.float32
        self.torch = None
        if self.torch_surface or args.device == "cuda":
            import torch
            self.torch = torch
            if args.device == "cpu":
                torch.set_num_threads(1)
                torch.set_num_interop_threads(1)
            self.torch_dtype = torch.float64 if args.precision == "double" else torch.float32
            self.device = torch.device(args.device)

    def supports(self, variant: str) -> bool:
        return True

    def load(self, variant, urdf, floating, model, max_robots):
        typed_model = load_model(self.articulus, urdf, self.args.precision, floating_base=floating)
        if self.torch_surface:
            return TorchLoaded(self, typed_model, floating)
        if self.args.device == "cuda":
            return CudaBindingsLoaded(self, typed_model)
        return CpuBindingsLoaded(self, typed_model)


class CpuBindingsLoaded:
    def __init__(self, adapter: Adapter, model):
        self.adapter, self.model = adapter, model

    def operations(self, states):
        B = self.adapter.articulus.batch
        dtype = self.adapter.np_dtype
        robots = states.q.shape[0]
        ws_type = B.BatchWorkspace if dtype == np.float64 else B.BatchWorkspace32
        ws = ws_type(self.model, robots, threads=self.adapter.args.threads)
        q = np.ascontiguousarray(states.q, dtype=dtype)
        v = np.ascontiguousarray(states.v, dtype=dtype)
        a = np.ascontiguousarray(states.a, dtype=dtype)
        tau = np.ascontiguousarray(states.tau, dtype=dtype)
        d = np.ascontiguousarray(states.direction, dtype=dtype)
        noop = lambda: None
        return {
            "RNEA": Operation(lambda: B.rnea(ws, q, v, a), noop, None,
                              lambda: np.asarray(B.rnea(ws, q, v, a), dtype=np.float64)),
            "ABA": Operation(lambda: B.aba(ws, q, v, tau), noop, None,
                             lambda: np.asarray(B.aba(ws, q, v, tau), dtype=np.float64)),
            "CRBA": Operation(lambda: B.crba(ws, q), noop, None,
                              lambda: np.asarray(B.crba(ws, q), dtype=np.float64)),
            "Minv": Operation(lambda: B.inverse_mass_matrix(ws, q), noop, None,
                              lambda: np.asarray(B.inverse_mass_matrix(ws, q), dtype=np.float64)),
            "RNEA-deriv": Operation(
                lambda: B.rnea_derivatives(ws, q, v, a, mass_matrix=True), noop, None,
                lambda: np.asarray(B.rnea_derivatives(ws, q, v, a, mass_matrix=True)[0],
                                   dtype=np.float64)),
            "ABA-deriv": Operation(
                lambda: B.aba_derivatives(ws, q, v, tau), noop, None,
                lambda: np.asarray(B.aba_derivatives(ws, q, v, tau)[0], dtype=np.float64)),
            "RNEA-jvp": Operation(
                lambda: B.rnea_jvp(ws, q, v, a, d, d, d), noop, None,
                lambda: np.asarray(B.rnea_jvp(ws, q, v, a, d, d, d)[1], dtype=np.float64)),
            "ABA-jvp": Operation(
                lambda: B.aba_jvp(ws, q, v, tau, d, d, d), noop, None,
                lambda: np.asarray(B.aba_jvp(ws, q, v, tau, d, d, d)[1], dtype=np.float64)),
            "M-matvec": Operation(
                lambda: B.mass_matvec(ws, q, d), noop, None,
                lambda: np.asarray(B.mass_matvec(ws, q, d), dtype=np.float64)),
            "Minv-matvec": Operation(
                lambda: B.inverse_mass_matvec(ws, q, d), noop, None,
                lambda: np.asarray(B.inverse_mass_matvec(ws, q, d), dtype=np.float64)),
            "RNEA-vjp": Operation(
                lambda: B.rnea_vjp(ws, q, v, a, d), noop, None,
                lambda: np.asarray(B.rnea_vjp(ws, q, v, a, d)[1], dtype=np.float64)),
            "ABA-vjp": Operation(
                lambda: B.aba_vjp(ws, q, v, tau, d), noop, None,
                lambda: np.asarray(B.aba_vjp(ws, q, v, tau, d)[2], dtype=np.float64)),
            "M-matvec-vjp": Operation(
                lambda: B.mass_matvec_vjp(ws, q, d, d), noop, None,
                lambda: np.asarray(B.mass_matvec_vjp(ws, q, d, d)[1], dtype=np.float64)),
            "Minv-matvec-vjp": Operation(
                lambda: B.inverse_mass_matvec_vjp(ws, q, d, d), noop, None,
                lambda: np.asarray(B.inverse_mass_matvec_vjp(ws, q, d, d)[1], dtype=np.float64)),
            "AG": Operation(
                lambda: B.centroidal_map(ws, q), noop, None,
                lambda: np.asarray(B.centroidal_map(ws, q), dtype=np.float64)),
            "CMM": Operation(
                lambda: B.centroidal_momentum(ws, q, v), noop, None,
                lambda: np.asarray(B.centroidal_momentum(ws, q, v), dtype=np.float64)),
        }


class CudaBindingsLoaded:
    def __init__(self, adapter: Adapter, model):
        self.adapter, self.model = adapter, model
        C = adapter.articulus.cuda
        double = adapter.np_dtype == np.float64
        self.device_model = (C.DeviceModel if double else C.DeviceModel32)(model)

    def operations(self, states):
        C = self.adapter.articulus.cuda
        torch = self.adapter.torch
        dtype = self.adapter.np_dtype
        double = dtype == np.float64
        robots, nv = states.v.shape
        q_h = np.ascontiguousarray(states.q, dtype=dtype)
        v_h = np.ascontiguousarray(states.v, dtype=dtype)
        a_h = np.ascontiguousarray(states.a, dtype=dtype)
        tau_h = np.ascontiguousarray(states.tau, dtype=dtype)
        d_h = np.ascontiguousarray(states.direction, dtype=dtype)
        q_t = torch.tensor(q_h, device="cuda")
        v_t = torch.tensor(v_h, device="cuda")
        a_t = torch.tensor(a_h, device="cuda")
        tau_t = torch.tensor(tau_h, device="cuda")
        d_t = torch.tensor(d_h, device="cuda")

        batch_type = C.Batch if double else C.Batch32
        dm = self.device_model
        # Separate Batch for AG/CMM (which take Batch rather than DeviceModel) and never bind
        # mutable a/tau together so RNEA cannot overwrite ABA's tau input or vice versa.
        res_qv = batch_type(dm, self.model, robots)
        res_qv.bind(q=q_t, v=v_t)
        e2e_qv = batch_type(dm, self.model, robots)
        sync = torch.cuda.synchronize

        # Pinned host tensors for end-to-end H2D -> compute -> D2H.
        pin = lambda arr: torch.as_tensor(arr).pin_memory()
        pq, pv, pa, ptau, pd = (pin(x) for x in (q_h, v_h, a_h, tau_h, d_h))

        def to_np(out, take=None, mat=False):
            if take is not None:
                out = out[take]
            arr = out.detach().cpu().numpy().astype(np.float64)
            return arr.reshape(robots, nv, nv) if mat else arr

        def download(out):
            if isinstance(out, tuple):
                return tuple(t.cpu().numpy() for t in out)
            return out.cpu().numpy()

        def e2e_stateless(fn, srcs, take=None):
            def run():
                args = [s.to("cuda", non_blocking=True) for s in srcs]
                out = fn(*args)
                if take is not None:
                    out = out[take] if isinstance(take, int) else tuple(out[i] for i in take)
                return download(out)
            return run

        def e2e_ag():
            e2e_qv.bind(q=pq.to("cuda", non_blocking=True))
            return download(C.centroidal_map_cuda(e2e_qv))

        def e2e_cmm():
            e2e_qv.bind(q=pq.to("cuda", non_blocking=True), v=pv.to("cuda", non_blocking=True))
            return download(C.centroidal_momentum_cuda(e2e_qv))

        specs = {
            "RNEA": (lambda q, v, a: C.rnea_cuda(dm, q, v, a), (q_t, v_t, a_t), (pq, pv, pa),
                     None, None, False),
            "ABA": (lambda q, v, t: C.aba_cuda(dm, q, v, t), (q_t, v_t, tau_t), (pq, pv, ptau),
                    None, None, False),
            "CRBA": (lambda q: C.crba_cuda(dm, q), (q_t,), (pq,), None, None, True),
            "Minv": (lambda q: C.inverse_mass_matrix_cuda(dm, q), (q_t,), (pq,), None, None, True),
            "RNEA-deriv": (lambda q, v, a: C.rnea_derivatives_cuda(dm, q, v, a, mass_matrix=True),
                           (q_t, v_t, a_t), (pq, pv, pa), None, 0, True),
            "ABA-deriv": (lambda q, v, t: C.aba_derivatives_cuda(dm, q, v, t),
                          (q_t, v_t, tau_t), (pq, pv, ptau), None, 0, True),
            "RNEA-jvp": (lambda q, v, a, dq, dv, da: C.rnea_jvp_cuda(dm, q, v, a, dq, dv, da),
                         (q_t, v_t, a_t, d_t, d_t, d_t), (pq, pv, pa, pd, pd, pd), None, None, False),
            "ABA-jvp": (lambda q, v, t, dq, dv, dt: C.aba_jvp_cuda(dm, q, v, t, dq, dv, dt),
                        (q_t, v_t, tau_t, d_t, d_t, d_t), (pq, pv, ptau, pd, pd, pd), None, None, False),
            "M-matvec": (lambda q, x: C.mass_matvec_cuda(dm, q, x),
                         (q_t, d_t), (pq, pd), None, None, False),
            "Minv-matvec": (lambda q, x: C.inverse_mass_matvec_cuda(dm, q, x),
                            (q_t, d_t), (pq, pd), None, None, False),
            "RNEA-vjp": (lambda q, v, a, tb: C.rnea_vjp_cuda(dm, q, v, a, tb),
                         (q_t, v_t, a_t, d_t), (pq, pv, pa, pd), (1, 2, 3), 1, False),
            "ABA-vjp": (lambda q, v, t, ab: C.aba_vjp_cuda(dm, q, v, t, ab),
                        (q_t, v_t, tau_t, d_t), (pq, pv, ptau, pd), (1, 2, 3), 2, False),
            "M-matvec-vjp": (lambda q, x, yb: C.mass_matvec_vjp_cuda(dm, q, x, yb),
                             (q_t, d_t, d_t), (pq, pd, pd), (1, 2), 1, False),
            "Minv-matvec-vjp": (lambda q, x, yb: C.inverse_mass_matvec_vjp_cuda(dm, q, x, yb),
                                (q_t, d_t, d_t), (pq, pd, pd), (1, 2), 1, False),
        }

        ops = {}
        for row, (fn, dev_args, host_args, e2e_take, check_take, is_mat) in specs.items():
            ops[row] = Operation(
                lambda fn=fn, dev_args=dev_args: fn(*dev_args),
                sync,
                e2e_stateless(fn, host_args, e2e_take),
                lambda fn=fn, dev_args=dev_args, check_take=check_take, is_mat=is_mat:
                    to_np(fn(*dev_args), check_take, is_mat))
        ops["AG"] = Operation(
            lambda _keep=(q_t, v_t): C.centroidal_map_cuda(res_qv),
            sync,
            e2e_ag,
            lambda: to_np(C.centroidal_map_cuda(res_qv)).reshape(robots, nv, 6).transpose(0, 2, 1))
        ops["CMM"] = Operation(
            lambda _keep=(q_t, v_t): C.centroidal_momentum_cuda(res_qv),
            sync,
            e2e_cmm,
            lambda: to_np(C.centroidal_momentum_cuda(res_qv)))
        return ops


class TorchLoaded:
    def __init__(self, adapter: Adapter, model, floating: bool):
        self.adapter, self.model, self.floating = adapter, model, floating

    def operations(self, states):
        import torch.autograd.forward_ad as fwad
        import articulus.torch as at

        torch = self.adapter.torch
        device = self.adapter.device
        dtype = self.adapter.torch_dtype
        cuda = device.type == "cuda"
        sync = torch.cuda.synchronize if cuda else (lambda: None)
        threads = {"threads": self.adapter.args.threads} if not cuda else {}
        jv = 6 if self.floating else 0
        m = self.model

        q_h = np.ascontiguousarray(states.q, dtype=self.adapter.np_dtype)
        v_h = np.ascontiguousarray(states.v, dtype=self.adapter.np_dtype)
        a_h = np.ascontiguousarray(states.a, dtype=self.adapter.np_dtype)
        tau_h = np.ascontiguousarray(states.tau, dtype=self.adapter.np_dtype)
        d_h = np.ascontiguousarray(states.direction, dtype=self.adapter.np_dtype)

        q = torch.tensor(q_h, dtype=dtype, device=device)
        v = torch.tensor(v_h, dtype=dtype, device=device)
        a = torch.tensor(a_h, dtype=dtype, device=device)
        tau = torch.tensor(tau_h, dtype=dtype, device=device)
        d = torch.tensor(d_h, dtype=dtype, device=device)
        base0 = q[:, :7].contiguous() if self.floating else None
        joints0 = q[:, 7:].contiguous() if self.floating else q

        def config(base, joints):
            if not self.floating:
                return joints
            return at.Configuration.from_blocks(m, at.SE3.from_value(base), joints)

        def val_op(name, fn, extra_dev, extra_host):
            def call(q_in, *ex_in):
                b_d = q_in[:, :7].contiguous() if self.floating else None
                j_d = q_in[:, 7:].contiguous() if self.floating else q_in
                with torch.no_grad():
                    return fn(config(b_d, j_d), *ex_in)

            if cuda:
                captured = capture_cuda_graph(torch, call, [q, *extra_dev],
                                              label=f"Articulus-Torch {name}")
                if captured is not None:
                    graph, static_in, static_out = captured
                    pinned_in = [pq, *extra_host]

                    def e2e(graph=graph, static_in=static_in, pinned_in=pinned_in,
                            out=static_out):
                        for s, p in zip(static_in, pinned_in):
                            s.copy_(p, non_blocking=True)
                        graph.replay()
                        return out.detach().cpu().numpy()

                    return Operation(graph.replay, sync, e2e,
                                     lambda out=static_out: out.detach().cpu().numpy().astype(
                                         np.float64))

            def comp():
                with torch.no_grad():
                    return fn(config(base0, joints0), *extra_dev)

            def e2e():
                q_d = pq.to(device, non_blocking=True)
                ex_d = [e.to(device, non_blocking=True) for e in extra_host]
                return call(q_d, *ex_d).cpu().numpy()

            return Operation(comp, sync, e2e if cuda else None,
                             lambda: comp().detach().cpu().numpy().astype(np.float64))

        def jvp_op(name, fn, extra_dev, extra_host):
            def call(q_in, d_in, *ex_in):
                b_d = q_in[:, :7].contiguous() if self.floating else None
                j_d = q_in[:, 7:].contiguous() if self.floating else q_in
                dj_d = d_in[:, jv:].contiguous() if self.floating else d_in
                with fwad.dual_level():
                    joints = fwad.make_dual(j_d, dj_d)
                    duals = [fwad.make_dual(e, d_in) for e in ex_in]
                    out = fn(config(b_d, joints), *duals)
                    return fwad.unpack_dual(out).tangent

            if cuda:
                captured = capture_cuda_graph(torch, call, [q, d, *extra_dev],
                                              label=f"Articulus-Torch {name}")
                if captured is not None:
                    graph, static_in, static_out = captured
                    pinned_in = [pq, pd, *extra_host]

                    def e2e(graph=graph, static_in=static_in, pinned_in=pinned_in,
                            out=static_out):
                        for s, p in zip(static_in, pinned_in):
                            s.copy_(p, non_blocking=True)
                        graph.replay()
                        return out.detach().cpu().numpy()

                    return Operation(graph.replay, sync, e2e,
                                     lambda out=static_out: out.detach().cpu().numpy().astype(
                                         np.float64))

            dj_dev = d[:, jv:].contiguous() if self.floating else d

            def comp():
                with fwad.dual_level():
                    joints = fwad.make_dual(joints0, dj_dev)
                    duals = [fwad.make_dual(e, d) for e in extra_dev]
                    out = fn(config(base0, joints), *duals)
                    return fwad.unpack_dual(out).tangent

            def e2e():
                q_d = pq.to(device, non_blocking=True)
                d_d = pd.to(device, non_blocking=True)
                ex_d = [e.to(device, non_blocking=True) for e in extra_host]
                return call(q_d, d_d, *ex_d).cpu().numpy()

            return Operation(comp, sync, e2e if cuda else None,
                             lambda: comp().detach().cpu().numpy().astype(np.float64))

        def vjp_op(name, fn, extra_dev, extra_host):
            def call(q_in, d_in, *ex_in):
                b_d = q_in[:, :7].contiguous() if self.floating else None
                j_d = (q_in[:, 7:].contiguous() if self.floating else q_in).detach().requires_grad_(True)
                inputs = [e.detach().requires_grad_(True) for e in ex_in]
                out = fn(config(b_d, j_d), *inputs)
                return torch.autograd.grad((out,), [j_d, *inputs], (d_in,))

            if cuda:
                captured = capture_cuda_graph(torch, call, [q, d, *extra_dev],
                                              label=f"Articulus-Torch {name}")
                if captured is not None:
                    graph, static_in, static_out = captured
                    pinned_in = [pq, pd, *extra_host]

                    def e2e(graph=graph, static_in=static_in, pinned_in=pinned_in,
                            outs=static_out):
                        for s, p in zip(static_in, pinned_in):
                            s.copy_(p, non_blocking=True)
                        graph.replay()
                        return tuple(g.detach().cpu().numpy() for g in outs)

                    return Operation(graph.replay, sync, e2e,
                                     lambda outs=static_out: outs[0].detach().cpu().numpy().astype(
                                         np.float64))

            def comp():
                joints = joints0.detach().requires_grad_(True)
                inputs = [e.detach().requires_grad_(True) for e in extra_dev]
                out = fn(config(base0, joints), *inputs)
                return torch.autograd.grad((out,), [joints, *inputs], (d,))

            def e2e():
                q_d = pq.to(device, non_blocking=True)
                d_d = pd.to(device, non_blocking=True)
                ex_d = [e.to(device, non_blocking=True) for e in extra_host]
                grads = call(q_d, d_d, *ex_d)
                return tuple(g.cpu().numpy() for g in grads)

            return Operation(comp, sync, e2e if cuda else None,
                             lambda: comp()[0].detach().cpu().numpy().astype(np.float64))

        pq = torch.as_tensor(q_h).pin_memory() if cuda else None
        pv = torch.as_tensor(v_h).pin_memory() if cuda else None
        pa = torch.as_tensor(a_h).pin_memory() if cuda else None
        ptau = torch.as_tensor(tau_h).pin_memory() if cuda else None
        pd = torch.as_tensor(d_h).pin_memory() if cuda else None

        return {
            "RNEA": val_op("RNEA", lambda c, v_, a_: at.rnea(m, c, v_, a_, **threads),
                           (v, a), (pv, pa)),
            "ABA": val_op("ABA", lambda c, v_, t_: at.aba(m, c, v_, t_, **threads),
                          (v, tau), (pv, ptau)),
            "M-matvec": val_op("M-matvec", lambda c, x_: at.mass_matvec(m, c, x_, **threads),
                               (d,), (pd,)),
            "Minv-matvec": val_op("Minv-matvec",
                                  lambda c, x_: at.inverse_mass_matvec(m, c, x_, **threads),
                                  (d,), (pd,)),
            "AG": val_op("AG", lambda c: at.centroidal_map(m, c, **threads), (), ()),
            "CMM": val_op("CMM", lambda c, v_: at.centroidal_momentum(m, c, v_, **threads),
                          (v,), (pv,)),
            "RNEA-jvp": jvp_op("RNEA-jvp", lambda c, v_, a_: at.rnea(m, c, v_, a_, **threads),
                               (v, a), (pv, pa)),
            "ABA-jvp": jvp_op("ABA-jvp", lambda c, v_, t_: at.aba(m, c, v_, t_, **threads),
                              (v, tau), (pv, ptau)),
            "RNEA-vjp": vjp_op("RNEA-vjp", lambda c, v_, a_: at.rnea(m, c, v_, a_, **threads),
                               (v, a), (pv, pa)),
            "ABA-vjp": vjp_op("ABA-vjp", lambda c, v_, t_: at.aba(m, c, v_, t_, **threads),
                              (v, tau), (pv, ptau)),
            "M-matvec-vjp": vjp_op("M-matvec-vjp",
                                   lambda c, x_: at.mass_matvec(m, c, x_, **threads),
                                   (d,), (pd,)),
            "Minv-matvec-vjp": vjp_op("Minv-matvec-vjp",
                                      lambda c, x_: at.inverse_mass_matvec(m, c, x_, **threads),
                                      (d,), (pd,)),
        }
