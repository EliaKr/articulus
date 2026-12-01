"""Bard (https://github.com/YueWang996/bard-pytorch-dynamics), PyTorch on the CPU or the GPU.

Bard computes from kinematics cached by ``update_kinematics(q, v)``; every timed call includes
it, since Articulus's algorithms compute their kinematics from (q, v) too. The derivatives and
products go through forward-mode autodiff (``torch.func.jvp``): reverse mode fails on Bard's
in-place updates ("modified by an inplace operation"), and a JVP needs a fresh Bard data object
per call (it fails on a captured one), which the timed call includes. A dense derivative is one
batched JVP per input coordinate (a column of every robot's Jacobian). M x is Bard's CRBA times
x. Bard has no M^-1, so no Minv rows, and no VJPs. The kinematics are compiled
(``enable_compilation``). Without Triton installed (its kernels fail under torch.func.jvp, and
were no faster for these rows), torch.compile runs on the CPU only.

Bard's floating base: q = [p, quaternion wxyz, joints], v and tau = [linear; angular, joints];
its joints follow its own order (matched to Articulus's by name).
"""

from __future__ import annotations

import numpy as np

from . import Operation, capture_cuda_graph
from common import URDFS


class Adapter:
    def __init__(self, args):
        import torch
        import bard

        self.torch, self.bard, self.args = torch, bard, args
        if args.device == "cpu":
            torch.set_num_threads(args.threads)
            torch.set_num_interop_threads(1)
        else:
            # TorchScript's GPU fuser crashes on dual tensors inside Bard's quat_to_rotmat_fast
            # once profiling triggers fusion on floating-base models.
            torch._C._jit_override_can_fuse_on_gpu(False)
        self.dtype = torch.float64 if args.precision == "double" else torch.float32
        self.device = torch.device(args.device)

    def supports(self, variant: str) -> bool:
        return not variant.endswith("-mimic")

    def release(self) -> None:
        if self.args.device == "cuda":
            self.torch.cuda.empty_cache()

    def load(self, variant, urdf, floating, model, max_robots):
        bard = self.bard
        robot = bard.build_model_from_urdf(str(URDFS[urdf]), floating_base=floating).to(
            dtype=self.dtype, device=self.device)
        # torch.compile of Bard's kinematics (its dynamics stay eager): G1, RNEA with
        # update_kinematics, 16 robots, 25% faster on one CPU thread. It needs Triton on the GPU.
        robot.enable_compilation(self.device.type == "cpu")
        if robot.nq != model.nq or robot.nv != model.nv:
            raise RuntimeError(f"{variant}: Bard dimensions ({robot.nq}, {robot.nv}) differ from "
                               f"Articulus ({model.nq}, {model.nv})")
        return Loaded(self, robot, floating, model, max_robots)


class Loaded:
    def __init__(self, adapter: Adapter, robot, floating: bool, model, max_robots: int):
        self.adapter, self.robot, self.floating = adapter, robot, floating
        self.data = None
        # perm[i] = the Articulus coordinate of Bard's tangent coordinate i.
        base = 6 if floating else 0
        articulus_index = {model.joint_name(body): model.v_index[body]
                           for body in range(1, model.num_bodies) if model.v_index[body] >= base}
        self.perm = np.array(list(range(base))
                             + [articulus_index[name] for name in robot.get_joint_names()])

    # ---- layouts ----

    def to_bard(self, states):
        """Bard's layout of every input letter (q, v, a, t(au), d(irection), Q (q tangent))."""
        perm = self.perm
        q, v, a, tau, d = states.q, states.v, states.a, states.tau, states.direction
        joints_q = q[:, (perm[6:] + 1) if self.floating else perm]
        if self.floating:
            q = np.concatenate([q[:, 4:7], q[:, 0:4], joints_q], axis=1)
            order = np.r_[3:6, 0:3, perm[6:]]
        else:
            q, order = joints_q, perm
        v, a, tau, d = v[:, order], a[:, order], tau[:, order], d[:, order]
        # The q tangent: the joints' entries of d, and d's base entries for the 7 base values.
        dq = np.concatenate([np.resize(d[:, :6], (d.shape[0], 7)), d[:, 6:]], axis=1) \
            if self.floating else d
        return {"q": q, "v": v, "a": a, "t": tau, "d": d, "Q": dq}

    def to_articulus(self, x: np.ndarray, matrix: bool) -> np.ndarray:
        """Bard's tangent order -> Articulus's along the last axis (and the one before)."""
        inverse = np.argsort(self.perm)
        x = x[..., inverse]
        return x[..., inverse, :] if matrix else x

    def tensor(self, x):
        torch = self.adapter.torch
        return torch.as_tensor(np.ascontiguousarray(x), dtype=self.adapter.dtype,
                               device=self.adapter.device)

    # ---- rows ----

    def operations(self, states):
        torch, bard, robot = self.adapter.torch, self.adapter.bard, self.robot
        robots = states.q.shape[0]
        host = self.to_bard(states)
        device = {key: self.tensor(value) for key, value in host.items()}
        cuda = self.adapter.args.device == "cuda"
        pinned = ({key: torch.as_tensor(np.ascontiguousarray(value),
                                        dtype=self.adapter.dtype).pin_memory()
                   for key, value in host.items()} if cuda else {})

        def sync():
            if cuda:
                torch.cuda.synchronize()

        self.data = None
        if cuda:
            torch.cuda.empty_cache()
        data = bard.create_data(robot, max_batch_size=robots)
        self.data = data

        def rnea(q, v, a, data=None):
            data = data if data is not None else bard.create_data(robot, max_batch_size=q.shape[0])
            bard.update_kinematics(robot, data, q, v)
            return bard.rnea(robot, data, a)

        def aba(q, v, tau, data=None):
            data = data if data is not None else bard.create_data(robot, max_batch_size=q.shape[0])
            bard.update_kinematics(robot, data, q, v)
            return bard.aba(robot, data, tau)

        def crba(q):
            bard.update_kinematics(robot, data, q, None)
            return bard.crba(robot, data)

        def jvp(f, primals, tangents):
            return torch.func.jvp(f, primals, tangents)

        # Stack multiple Jacobian columns along the batch axis into each torch.func.jvp call and
        # preallocate the basis tangent tensors once per (robots, dims), capping stacked batch size
        # to avoid OOM at large B.
        max_jvp_batch = 2048 if cuda else 512

        def make_dense_plan(dims):
            total = sum(dims)
            chunk = max(1, min(total, max_jvp_batch // robots))
            plan = []
            for start in range(0, total, chunk):
                end = min(total, start + chunk)
                cols = end - start
                tangents = []
                offset = 0
                for dim in dims:
                    t = torch.zeros(cols, robots, dim, dtype=self.adapter.dtype,
                                    device=self.adapter.device)
                    lo = max(start, offset)
                    hi = min(end, offset + dim)
                    if lo < hi:
                        idx = torch.arange(lo, hi, device=self.adapter.device)
                        t[idx - start, :, idx - offset] = 1.0
                    tangents.append(t.reshape(cols * robots, dim))
                    offset += dim
                plan.append((cols, tuple(tangents)))
            return dims, plan

        def dense_with_plan(f, primals, plan_spec, extra=()):
            dims, plan = plan_spec
            pieces = []
            for cols, tangents in plan:
                if cols == 1:
                    p_rep = primals
                    e_rep = extra
                else:
                    p_rep = tuple(p.repeat(cols, 1) for p in primals)
                    e_rep = tuple(e.repeat(cols, 1) for e in extra)
                fn = f if not e_rep else (lambda *ps, _e=e_rep: f(*ps, *_e))
                _, t_out = jvp(fn, p_rep, tangents)
                pieces.append(t_out.view(cols, robots, robot.nv).permute(1, 2, 0))
            full = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)
            return list(torch.split(full, dims, dim=-1))

        q, v, a, tau, d, dq = (device[k] for k in "qvatdQ")
        letters = {"RNEA": "qva", "ABA": "qvt", "CRBA": "q", "RNEA-deriv": "qva",
                   "ABA-deriv": "qvt", "RNEA-jvp": "qvaQd", "ABA-jvp": "qvtQd", "M-matvec": "qd"}

        operations = {}
        for row, row_letters in letters.items():
            is_jvp = row.endswith("-jvp")
            use_inf = not row.endswith(("-deriv", "-jvp"))
            can_graph = cuda and not (self.floating and row not in ("CRBA", "M-matvec"))
            # Capture CUDA graphs (and build dense-derivative basis plans) lazily per row so only
            # one row's graph pool / tangent buffers live in VRAM or host RAM at a time.
            state = {"init": False, "captured": None, "plan": None}

            def get_plan(state=state, row=row):
                if state["plan"] is None:
                    if row == "RNEA-deriv":
                        state["plan"] = make_dense_plan((robot.nq, robot.nv))
                    elif row == "ABA-deriv":
                        state["plan"] = make_dense_plan((robot.nq, robot.nv, robot.nv))
                return state["plan"]

            def call_row(x, row=row, get_plan=get_plan):
                if row == "RNEA-deriv":
                    return dense_with_plan(rnea, (x["q"], x["v"]), get_plan(), extra=(x["a"],))
                if row == "ABA-deriv":
                    return dense_with_plan(aba, (x["q"], x["v"], x["t"]), get_plan())
                return self.call_with(row, x, rnea, aba, crba, jvp, None, None)

            def call_tuple(*args, row_letters=row_letters, use_inf=use_inf, call_row=call_row):
                x = dict(zip(row_letters, args))
                with torch.inference_mode(mode=use_inf):
                    return call_row(x)

            dev_in = [device[k] for k in row_letters]
            pinned_in = [pinned[k] for k in row_letters] if cuda else []
            dev_map = {k: device[k] for k in row_letters}

            def ensure(state=state, can_graph=can_graph, call_tuple=call_tuple, dev_in=dev_in,
                       row=row, get_plan=get_plan):
                if not state["init"]:
                    state["init"] = True
                    get_plan()
                    if can_graph:
                        state["captured"] = capture_cuda_graph(torch, call_tuple, dev_in,
                                                               label=f"Bard {row}")
                return state["captured"]

            def compute(ensure=ensure, call_row=call_row, dev_map=dev_map, use_inf=use_inf):
                cap = ensure()
                if cap is not None:
                    cap[0].replay()
                    return cap[2]
                with torch.inference_mode(mode=use_inf):
                    return call_row(dev_map)

            def result_fn(ensure=ensure, call_row=call_row, dev_map=dev_map, use_inf=use_inf,
                          row=row):
                cap = ensure()
                if cap is not None:
                    out = cap[2]
                else:
                    with torch.inference_mode(mode=use_inf):
                        out = call_row(dev_map)
                return self.checked(row, out)

            def end_to_end(ensure=ensure, call_row=call_row, row_letters=row_letters,
                           pinned_in=pinned_in, is_jvp=is_jvp, use_inf=use_inf):
                cap = ensure()
                if cap is not None:
                    graph, static_in, static_out = cap
                    for s, p in zip(static_in, pinned_in):
                        s.copy_(p, non_blocking=True)
                    graph.replay()
                    e2e_outs = ((static_out[1],) if is_jvp
                                else (static_out if isinstance(static_out, (list, tuple))
                                      else (static_out,)))
                    return [o.detach().cpu().numpy() for o in e2e_outs]
                placed = {k: p.to(self.adapter.device, non_blocking=True)
                          for k, p in zip(row_letters, pinned_in)}
                with torch.inference_mode(mode=use_inf):
                    out = call_row(placed)
                if is_jvp:
                    out = (out[1],)
                return [o.detach().cpu().numpy()
                        for o in (out if isinstance(out, (list, tuple)) else [out])]

            operations[row] = Operation(compute, sync, end_to_end if cuda else None, result_fn)
        return operations

    def call_with(self, row, x, rnea, aba, crba, jvp, dense_rnea, dense_aba):
        torch = self.adapter.torch
        if row == "RNEA":
            return rnea(x["q"], x["v"], x["a"], self.data)
        if row == "ABA":
            return aba(x["q"], x["v"], x["t"], self.data)
        if row == "CRBA":
            return crba(x["q"])
        if row == "RNEA-deriv":
            return dense_rnea(x["q"], x["v"], x["a"])
        if row == "ABA-deriv":
            return dense_aba(x["q"], x["v"], x["t"])
        if row == "RNEA-jvp":
            return jvp(rnea, (x["q"], x["v"], x["a"]), (x["Q"], x["d"], x["d"]))
        if row == "ABA-jvp":
            return jvp(aba, (x["q"], x["v"], x["t"]), (x["Q"], x["d"], x["d"]))
        return torch.bmm(crba(x["q"]), x["d"].unsqueeze(-1)).squeeze(-1)

    def checked(self, row: str, output) -> np.ndarray:
        """The output Articulus's reference returns for `row`, in Articulus's layout."""
        if row.endswith("-deriv"):
            output = output[0]
        elif row.endswith("-jvp"):
            output = output[1]
        result = output.detach().cpu().numpy().astype(np.float64)
        if self.floating:     # checked at the nominal pose: values only
            swap = lambda x: np.concatenate([x[..., 3:6], x[..., 0:3], x[..., 6:]], axis=-1)
            if row == "CRBA":
                result = swap(np.swapaxes(swap(result), -1, -2))
            else:
                result = swap(result)
            inverse = np.argsort(np.r_[0:6, self.perm[6:]])
            result = result[..., inverse]
            return result[..., inverse, :] if row == "CRBA" else result
        return self.to_articulus(result, row in ("CRBA", "RNEA-deriv", "ABA-deriv"))
