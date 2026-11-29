"""GRiD (https://github.com/A2R-Lab/GRiD), generated CUDA kernels per robot (GPU only).

register_robot generates, compiles and caches each model variant's library (once, before any
timing; the launch configuration baked in is GRiD's autotuned one for the robot and GPU when
grid_assets/launch_configs has it). "compute" rows call the torch surface on device-resident
tensors, replayed as a CUDA graph where capture works; "end-to-end" rows call the numpy handle,
which uploads, computes and downloads in every call (the torch surface with host copies for
the rows the numpy handle lacks). The values and dense derivatives are native; the VJPs are
GRiD's autograd (its backward forms the dense gradient, then contracts it); M x and M^-1 x are
GRiD's matrix times x; AG and CMM both come from ccrba (A_G and h in one call). GRiD has no
JVPs.

GRiD's layout: the floating base q = [p, quaternion xyzw, joints], v and tau = [linear;
angular, joints], the joints in the URDF's order (matched to Articulus's by name).
"""

from __future__ import annotations

import os

import numpy as np

from . import Operation
from common import URDFS

ALGORITHMS = ["inverse_dynamics", "aba", "crba", "minv", "inverse_dynamics_gradient",
              "forward_dynamics_gradient", "ccrba"]


class Adapter:
    def __init__(self, args):
        if args.device != "cuda":
            raise SystemExit("GRiD runs on CUDA only")
        os.environ.setdefault("GRID_RBD_QUIET", "1")
        # GRiD reads ATen's C++ standard from torch's API include directory only; a system
        # torch keeps ATen elsewhere, so the detection falls back to C++17 and the build fails.
        os.environ.setdefault("GRID_RBD_CXX_STD", "c++20")
        # A system glog must be told how it is consumed, or torch's headers do not build.
        os.environ.setdefault("NVCC_APPEND_FLAGS", "-DGLOG_USE_GLOG_EXPORT")
        import torch
        import grid_rbd

        self.torch, self.grid, self.args = torch, grid_rbd, args
        self.dtype_name = "float32" if args.precision == "float" else "float64"
        self.np_dtype = np.float32 if args.precision == "float" else np.float64
        self.dtype = torch.float32 if args.precision == "float" else torch.float64

    def supports(self, variant: str) -> bool:
        return True

    def release(self) -> None:
        """Returns the device memory the previous model's tensors and CUDA graphs left in
        PyTorch's cache: GRiD's own workspaces are allocated outside it."""
        self.torch.cuda.empty_cache()

    def load(self, variant, urdf, floating, model, max_robots):
        common = dict(urdf_path=str(URDFS[urdf]), floating_base=floating, dtype=self.dtype_name,
                      max_batch_size=max_robots, algorithm_list=ALGORITHMS,
                      enable_mujoco_kernels=False)
        name = f"articulus-bench-{variant}-{self.dtype_name}"
        handle = self.grid.register_robot(name, backend="torch", **common)
        host_handle = self.grid.register_robot(name, backend="numpy", **common)
        if handle.nq != model.nq or handle.nv != model.nv:
            raise RuntimeError(f"{variant}: GRiD dimensions ({handle.nq}, {handle.nv}) differ "
                               f"from Articulus ({model.nq}, {model.nv})")
        return Loaded(self, handle, host_handle, floating, model)


class CudaGraph:
    """`function` captured once on static inputs; a call replays it (its outputs are the graph's
    own tensors). None when capture fails."""

    @staticmethod
    def capture(torch, function, inputs):
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    function(*inputs)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = function(*inputs)
            return graph, outputs
        except Exception as error:
            torch.cuda.synchronize()
            print(f"NOTE GRiD: CUDA graph capture failed, eager ({type(error).__name__})",
                  flush=True)
            return None


class Loaded:
    def __init__(self, adapter: Adapter, handle, host_handle, floating: bool, model):
        self.adapter, self.handle, self.host, self.floating = adapter, handle, host_handle, floating
        # perm[i] = the Articulus coordinate of GRiD's tangent coordinate i.
        base = 6 if floating else 0
        articulus_index = {model.joint_name(body): model.v_index[body]
                           for body in range(1, model.num_bodies) if model.v_index[body] >= base}
        perm = list(np.r_[3:6, 0:3]) if floating else []
        joints = [j for j in handle.model_descriptor["joints"]
                  if j["kind"] != "floating" and j["owns_coordinates"]]
        order = sorted(joints, key=lambda j: j["v_start"])
        for joint in order:
            if joint["local_nv"] != 1 or joint["local_nq"] != 1:
                raise RuntimeError(f"GRiD joint {joint['name']} has more than one coordinate")
            perm.append(articulus_index[joint["name"]])
        self.perm = np.array(perm)
        if sorted(self.perm) != list(range(model.nv)):
            raise RuntimeError("GRiD's joints do not cover Articulus's coordinates")

    # ---- layouts ----

    def to_grid(self, states):
        perm = self.perm
        q = states.q
        if self.floating:
            q = np.concatenate([q[:, 4:7], q[:, 1:4], q[:, 0:1], q[:, perm[6:] + 1]], axis=1)
        else:
            q = q[:, perm]
        cast = lambda x: np.ascontiguousarray(x, dtype=self.adapter.np_dtype)
        return {"q": cast(q), "v": cast(states.v[:, perm]), "a": cast(states.a[:, perm]),
                "t": cast(states.tau[:, perm]), "d": cast(states.direction[:, perm])}

    def to_articulus(self, row: str, x: np.ndarray) -> np.ndarray:
        inverse = np.argsort(self.perm)
        x = np.asarray(x, dtype=np.float64)
        if row in ("CRBA", "Minv"):
            return x[:, inverse][:, :, inverse]
        if row in ("RNEA-deriv", "ABA-deriv"):        # [d/dq | d/dv ...]: the q block
            return x[:, :, :len(inverse)][:, inverse][:, :, inverse]
        if row == "AG":                                # rows [linear; angular] -> [angular; linear]
            return x[:, [3, 4, 5, 0, 1, 2]][:, :, inverse]
        if row == "CMM":
            return x[:, [3, 4, 5, 0, 1, 2]]
        return x[:, inverse]

    # ---- rows ----

    def operations(self, states):
        torch, h, host = self.adapter.torch, self.handle, self.host
        robots = states.q.shape[0]
        arrays = self.to_grid(states)
        pinned = {k: torch.from_numpy(v).pin_memory() for k, v in arrays.items()}
        device = {k: v.to("cuda", non_blocking=True) for k, v in pinned.items()}
        torch.cuda.synchronize()

        def bmm(m, x):
            return torch.bmm(m, x.unsqueeze(-1)).squeeze(-1)

        def symmetric(m):   # GRiD may store only the upper triangle of M^-1
            return torch.triu(m) + torch.triu(m, 1).transpose(-1, -2)

        def vjp(f, primals, bar):
            primals = [p.detach().requires_grad_() for p in primals]
            out = f(*primals)
            return (out, *torch.autograd.grad(out, primals, grad_outputs=bar))

        # row: (torch function of device tensors, input letters, numpy-handle call or None)
        rows = {
            "RNEA": (lambda q, v, a: h.inverse_dynamics(q, v, a), "qva",
                     lambda x: host.inverse_dynamics(x["q"], x["v"], x["a"])),
            "ABA": (lambda q, v, t: h.aba(q, v, t), "qvt",
                    lambda x: host.aba(x["q"], x["v"], x["t"])),
            "CRBA": (lambda q: h.crba(q), "q", lambda x: host.crba(x["q"])),
            "Minv": (lambda q: h.minv(q), "q", lambda x: host.minv(x["q"])),
            "AG": (lambda q, v: h.ccrba(q, v)[0], "qv", lambda x: host.ccrba(x["q"], x["v"])),
            "CMM": (lambda q, v: h.ccrba(q, v)[1], "qv", lambda x: host.ccrba(x["q"], x["v"])),
            "RNEA-deriv": (lambda q, v, a: h.inverse_dynamics_gradient(q, v, a), "qva",
                           lambda x: host.inverse_dynamics_gradient(x["q"], x["v"], x["a"])),
            "ABA-deriv": (lambda q, v, t: h.forward_dynamics_gradient(q, v, t), "qvt",
                          lambda x: host.forward_dynamics_gradient(x["q"], x["v"], x["t"])),
            "M-matvec": (lambda q, d: bmm(h.crba(q), d), "qd", None),
            "Minv-matvec": (lambda q, d: bmm(symmetric(h.minv(q)), d), "qd", None),
            # qdd is not differentiable in GRiD's inverse_dynamics: (q_bar, v_bar) only.
            "RNEA-vjp": (lambda q, v, a, d: vjp(lambda q_, v_: h.inverse_dynamics(q_, v_, a),
                                                (q, v), d), "qvad", None),
            "ABA-vjp": (lambda q, v, t, d: vjp(lambda q_, v_, t_: h.aba(q_, v_, t_),
                                               (q, v, t), d), "qvtd", None),
        }

        def sync():
            torch.cuda.synchronize()

        operations = {}
        for row, (function, letters, numpy_call) in rows.items():
            inputs = [device[k] for k in letters]
            graph = None if row.endswith("-vjp") else CudaGraph.capture(torch, function, inputs)
            last = [None]
            if graph is not None:
                compute = graph[0].replay
                result = lambda graph=graph, row=row: self.checked(row, graph[1])
            else:
                def compute(function=function, inputs=inputs, last=last):
                    last[0] = function(*inputs)

                def result(function=function, inputs=inputs, row=row):
                    return self.checked(row, function(*inputs))

            if numpy_call is not None:
                def end_to_end(numpy_call=numpy_call):
                    return numpy_call(arrays)
            else:
                is_vjp = row.endswith("-vjp")

                def end_to_end(function=function, letters=letters, is_vjp=is_vjp):
                    placed = [pinned[k].to("cuda", non_blocking=True) for k in letters]
                    out = function(*placed)
                    if is_vjp:
                        out = out[1:]
                    return [o.detach().cpu().numpy()
                            for o in (out if isinstance(out, tuple) else (out,))]
            operations[row] = Operation(compute, sync, end_to_end, result)
        return operations

    def checked(self, row: str, output) -> np.ndarray:
        if row.endswith("-vjp"):
            output = output[1]                    # q_bar
        output = output.detach().cpu().numpy()
        if row == "Minv":                         # on the host: the device can be full here
            output = np.triu(output) + np.triu(output, 1).swapaxes(-1, -2)
        return self.to_articulus(row, output)
