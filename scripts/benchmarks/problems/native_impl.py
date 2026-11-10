"""Articulus's native (NumPy) batch paths, and the trajectory-optimization problems of every
library.

The trajopt problems are timed end to end, from host inputs to host outputs, as a solver that
runs on the host consumes them: the knots' states go in, the dynamics and their dense
derivatives come out, in each library's own layout (converted to the canonical one untimed).
"""

from __future__ import annotations

import numpy as np

from . import spec


class ArticulusSimdSimulation:
    """sim / sim_dr on articulus.batch: SIMD dynamics and integration, NumPy controller."""

    mode = "end-to-end"

    def __init__(self, model_name, robots, precision, inputs, info):
        import articulus
        self.batch = articulus.batch
        self.dtype = np.float32 if precision == "float" else np.float64
        self.model = spec.load_articulus(articulus, model_name, precision)
        workspace_type = (self.batch.BatchWorkspace if precision == "double"
                          else self.batch.BatchWorkspace32)
        self.workspace = workspace_type(self.model, robots, threads=1)
        self.robots = robots
        self.lib = type("Lib", (), {"name": "Articulus"})
        as_batch_last = lambda x: np.ascontiguousarray(x.T.astype(self.dtype))
        self.q0, self.v0 = as_batch_last(inputs.q), as_batch_last(inputs.v)
        self.target = as_batch_last(inputs.q_target)
        self.kp = info.kp.astype(self.dtype)[:, None]
        self.kd = info.kd.astype(self.dtype)[:, None]
        self.tau = np.zeros_like(self.v0)
        if inputs.scale is not None:
            self._upload(inputs.scale)

    def _upload(self, scale):
        bodies = range(self.model.num_bodies)
        mass = np.array([self.model.inertia(b).mass for b in bodies])
        com = np.array([self.model.inertia(b).com for b in bodies])
        rot = np.array([self.model.inertia(b).inertia_com for b in bodies])
        full = np.concatenate([np.ones((1, self.robots)), scale.T], axis=0)  # (bodies, robots)
        cast = lambda x: np.ascontiguousarray(x.astype(self.dtype))
        self.workspace.upload_inertias(
            cast(full * mass[:, None]),
            cast(np.broadcast_to(com[:, :, None], com.shape + (self.robots,))),
            cast(full[:, None, None, :] * rot[:, :, :, None]))

    def run(self):
        q, v, tau = self.q0, self.v0.copy(), self.tau
        for _ in range(spec.SIM_STEPS):
            tau[6:] = self.kp * (self.target - q[7:]) - self.kd * v[6:]
            a = np.asarray(self.batch.aba(self.workspace, q, v, tau))
            v += spec.DT * a
            q = np.asarray(self.batch.integrate(self.workspace, q, v, spec.DT))
        return q, v

    def outputs(self, result):
        q, v = result
        return {"q": q.T.astype(np.float64), "v": v.T.astype(np.float64)}


# ---- trajectory optimization ----------------------------------------------------------------


class Trajopt:
    """Subclasses set `lib.name` and implement `run`, returning the library's outputs, and
    `canonical`, converting them to {name: (robots, ...) array} in the canonical layout."""

    mode = "end-to-end"

    def outputs(self, result):
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.canonical(result).items()}


def _named(name):
    return type("Lib", (), {"name": name})


class ArticulusTrajopt(Trajopt):
    def __init__(self, problem, model_name, robots, precision, device, inputs):
        import articulus
        self.problem, self.device = problem, device
        self.dtype = np.float32 if precision == "float" else np.float64
        model = spec.load_articulus(articulus, model_name, precision)
        self.lib = _named("Articulus")
        as_batch_last = lambda x: np.ascontiguousarray(x.T.astype(self.dtype))
        self.q, self.v = as_batch_last(inputs.q), as_batch_last(inputs.v)
        self.x = as_batch_last(inputs.tau if problem == "trajopt_fd" else inputs.a)
        if device == "cpu":
            self.ns = articulus.batch
            workspace_type = (self.ns.BatchWorkspace if precision == "double"
                              else self.ns.BatchWorkspace32)
            self.workspace = workspace_type(model, robots, threads=1)
        else:
            self.ns = articulus.cuda
            device_model = (self.ns.DeviceModel if precision == "double"
                            else self.ns.DeviceModel32)(model)
            self.batch = (self.ns.Batch if precision == "double" else self.ns.Batch32)(
                device_model, model, robots)
            self._device_model = device_model

    def run(self):
        ns = self.ns
        if self.device == "cpu":
            if self.problem == "trajopt_fd":
                return ns.aba_derivatives(self.workspace, self.q, self.v, self.x)
            tau = ns.rnea(self.workspace, self.q, self.v, self.x)
            dq, dv = ns.rnea_derivatives(self.workspace, self.q, self.v, self.x)
            return tau, dq, dv, ns.crba(self.workspace, self.q)
        if self.problem == "trajopt_fd":
            self.batch.upload(q=self.q, v=self.v, tau=self.x)
            return ns.aba_derivatives(self.batch)
        self.batch.upload(q=self.q, v=self.v, a=self.x)
        dq, dv = ns.rnea_derivatives(self.batch)
        mass = ns.crba(self.batch)
        tau = ns.rnea(self.batch)
        return tau, dq, dv, mass

    def canonical(self, result):
        last = lambda x: np.moveaxis(np.asarray(x), -1, 0)
        if self.problem == "trajopt_fd":
            dq, dv, dtau, a = result
            return {"x": last(a), "dq": last(dq), "dv": last(dv), "dx": last(dtau)}
        tau, dq, dv, mass = result
        return {"x": last(tau), "dq": last(dq), "dv": last(dv), "dx": last(mass)}


class ArticulusResidentTrajopt(Trajopt):
    """The same iteration on inputs already on the device, as PyTorch tensors, results left there:
    upload_cuda, then the dense *_cuda calls writing into preallocated out= tensors."""

    mode = "device-resident"

    def __init__(self, problem, model_name, robots, precision, inputs):
        import articulus
        import torch
        self.torch, self.cu, self.problem = torch, articulus.cuda, problem
        model = spec.load_articulus(articulus, model_name, precision)
        self.lib = _named("Articulus")
        dtype = torch.float32 if precision == "float" else torch.float64
        tensor = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=dtype, device="cuda")
        self.q, self.v = tensor(inputs.q), tensor(inputs.v)
        self.x = tensor(inputs.tau if problem == "trajopt_fd" else inputs.a)
        float32 = precision == "float"
        device_model = (self.cu.DeviceModel32 if float32 else self.cu.DeviceModel)(model)
        self.batch = (self.cu.Batch32 if float32 else self.cu.Batch)(device_model, model, robots)
        self._device_model = device_model
        nv = model.nv
        matrix = lambda: torch.empty(robots, nv * nv, dtype=dtype, device="cuda")
        self.out = (matrix(), matrix(), matrix(), torch.empty(robots, nv, dtype=dtype, device="cuda"))

    def run(self):
        cu, out = self.cu, self.out
        if self.problem == "trajopt_fd":
            self.batch.upload_cuda(q=self.q, v=self.v, tau=self.x)
            cu.aba_derivatives_cuda(self.batch, out=out)       # (da/dq, da/dv, da/dtau, a)
        else:
            self.batch.upload_cuda(q=self.q, v=self.v, a=self.x)
            cu.rnea_cuda(self.batch, out=out[3])
            cu.rnea_derivatives_cuda(self.batch, out=(out[0], out[1]))
            cu.crba_cuda(self.batch, out=out[2])
        self.torch.cuda.synchronize()
        return out

    def canonical(self, result):
        dq, dv, dx, x = (t.double().cpu().numpy() for t in result)
        robots, nv = x.shape
        square = lambda m: m.reshape(robots, nv, nv)
        return {"x": x, "dq": square(dq), "dv": square(dv), "dx": square(dx)}


def make_trajopt(library, problem, model_name, robots, precision, device, inputs, not_supported,
                 resident=False):
    if resident and device != "cuda":
        raise not_supported("device-resident inputs and outputs are a CUDA mode")
    if library == "articulus":
        if resident:
            return ArticulusResidentTrajopt(problem, model_name, robots, precision, inputs)
        return ArticulusTrajopt(problem, model_name, robots, precision, device, inputs)
    if library == "frax":
        from . import frax_impl
        return frax_impl.Trajopt(problem, model_name, robots, precision, device, inputs, resident)
    from . import torch_impl
    if library == "grid":
        if device == "cpu":
            raise not_supported("GRiD runs on CUDA only")
        return torch_impl.GridTrajopt(problem, model_name, robots, precision, device, inputs,
                                      resident)
    if resident:
        raise not_supported("Bard's autograd does not differentiate ABA or RNEA with respect to q")
    return torch_impl.BardTrajopt(problem, model_name, robots, precision, device, inputs)
