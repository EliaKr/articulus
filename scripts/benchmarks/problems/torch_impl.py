"""The problems in PyTorch, for Articulus (articulus.torch), GRiD (its torch handle) and Bard.

One implementation of each problem's loop (integrator, controller, solver, loss) runs on every
library; a library supplies only its dynamics and kinematics, in its own layout. Articulus keeps
its floating base as an `articulus.torch.SE3`, the others as plain tensors in their own
quaternion order, and all of them integrate with the same map, the SE(3) exponential of the
body twist (Articulus's and Pinocchio's `integrate`).
"""

from __future__ import annotations

import numpy as np
import torch

from . import spec


# ---- the integrator and the controller ------------------------------------------------------


def _cross(a, b):
    return torch.linalg.cross(a, b, dim=-1)


def _quat_mul(a, b):
    """wxyz quaternions, (..., 4)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], dim=-1)


def _quat_rotate(quat, x):
    w, u = quat[..., :1], quat[..., 1:]
    t = 2.0 * _cross(u, x)
    return x + w * t + _cross(u, t)


def _se3_exp_increment(omega, v):
    """(quaternion wxyz, translation) of exp([omega; v]^), the body-frame increment."""
    theta2 = (omega * omega).sum(-1, keepdim=True)
    small = theta2 < 1e-8
    # The closed forms run on a safe argument where the series is used instead, so that the
    # branch torch.where discards has a finite gradient (inf * 0 would give NaN).
    safe2 = torch.where(small, torch.ones_like(theta2), theta2)
    theta = torch.sqrt(safe2)
    half = 0.5 * theta
    sinc_half = torch.where(small, 0.5 - theta2 / 48.0, torch.sin(half) / theta)
    cos_half = torch.where(small, 1.0 - theta2 / 8.0, torch.cos(half))
    quat = torch.cat([cos_half, sinc_half * omega], dim=-1)
    c1 = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / safe2)
    c2 = torch.where(small, 1.0 / 6.0 - theta2 / 120.0, (theta - torch.sin(theta)) / (safe2 * theta))
    w_x_v = _cross(omega, v)
    return quat, v + c1 * w_x_v + c2 * _cross(omega, w_x_v)


class PlainBase:
    """A floating base stored as plain tensors: q = [p, quat, joints] with the quaternion in
    `order` ("xyzw" for GRiD, "wxyz" for Bard), v = [v, omega, joints] in the body frame."""

    def __init__(self, order: str):
        self.order = order

    def quat(self, q):
        quat = q[:, 3:7]
        return quat[:, [3, 0, 1, 2]] if self.order == "xyzw" else quat

    def assemble(self, p, quat, joints):
        if self.order == "xyzw":
            quat = quat[:, [1, 2, 3, 0]]
        return torch.cat([p, quat, joints], dim=1)

    def integrate(self, q, v, dt):
        quat = self.quat(q)
        dquat, dp = _se3_exp_increment(dt * v[:, 3:6], dt * v[:, 0:3])
        new_quat = _quat_mul(quat, dquat)
        new_quat = new_quat / new_quat.norm(dim=-1, keepdim=True)
        return self.assemble(q[:, 0:3] + _quat_rotate(quat, dp), new_quat,
                             q[:, 7:] + dt * v[:, 6:])

    @staticmethod
    def joints(q):
        return q[:, 7:]


def pd_torques(kp, kd, q_joints, v_joints, target):
    joints = kp * (target - q_joints) - kd * v_joints
    return torch.cat([torch.zeros_like(joints[:, :6]), joints], dim=1)


def open_loop_torques(u):
    return torch.cat([torch.zeros_like(u[:, :6]), u], dim=1)


def _vee_skew_part(m):
    """vee of (m - m^T) / 2 for (..., 3, 3)."""
    return 0.5 * torch.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0],
                              m[..., 1, 0] - m[..., 0, 1]], dim=-1)


def _rotation_exp(theta):
    """Rodrigues, (..., 3) -> (..., 3, 3), with the safe-argument guard of _se3_exp_increment."""
    angle2 = (theta * theta).sum(-1, keepdim=True)[..., None]
    small = angle2 < 1e-8
    safe2 = torch.where(small, torch.ones_like(angle2), angle2)
    angle = torch.sqrt(safe2)
    k = torch.zeros(theta.shape[:-1] + (3, 3), dtype=theta.dtype, device=theta.device)
    k[..., 0, 1], k[..., 0, 2], k[..., 1, 2] = -theta[..., 2], theta[..., 1], -theta[..., 0]
    k = k - k.transpose(-1, -2)
    a = torch.where(small, 1.0 - angle2 / 6.0, torch.sin(angle) / angle)
    b = torch.where(small, 0.5 - angle2 / 24.0, (1.0 - torch.cos(angle)) / safe2)
    eye = torch.eye(3, dtype=theta.dtype, device=theta.device)
    return eye + a * k + b * (k @ k)


# ---- libraries ------------------------------------------------------------------------------


class Library:
    """A library's dynamics and kinematics on its own layout. Subclasses set `base`."""

    name = ""
    supports_parameters = False

    def __init__(self, model_name: str, robots: int, precision: str, device: str):
        self.model_name = model_name
        self.robots = robots
        self.dtype = torch.float32 if precision == "float" else torch.float64
        self.device = torch.device(device)

    def tensor(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=self.dtype, device=self.device)

    # q and v from and to the canonical layout (untimed)
    def q_in(self, q):
        raise NotImplementedError

    def q_out(self, q) -> np.ndarray:
        raise NotImplementedError

    def v_in(self, v):
        return self.tensor(spec.swap_base(v))

    # q as a list of tensors and back (CUDA graphs capture tensors only)
    @staticmethod
    def flatten_q(q):
        return [q]

    def unflatten_q(self, tensors):
        return tensors[0]

    def v_out(self, v) -> np.ndarray:
        return spec.swap_base(v.detach().cpu().double().numpy())

    def joints(self, q):
        return self.base.joints(q)

    def integrate(self, q, v, dt):
        return self.base.integrate(q, v, dt)

    def forward_dynamics(self, q, v, tau):
        raise NotImplementedError

    def set_parameters(self, scale: np.ndarray) -> None:
        raise NotImplementedError

    def frames(self, q):
        """World rotations (B, F, 3, 3), positions (B, F, 3) and world-aligned Jacobians
        (B, F, 6, nv), rows [linear; angular], of the IK frames."""
        raise NotImplementedError

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()


class ArticulusTorch(Library):
    name = "Articulus"
    supports_parameters = True

    def __init__(self, model_name, robots, precision, device, ik=False):
        super().__init__(model_name, robots, precision, device)
        import articulus
        import articulus.torch as at
        self.at = at
        self.model = spec.load_articulus(articulus, model_name, precision, ik_frames=ik)
        self.joint_bodies = list(range(2, self.model.num_bodies))
        self.workspace = None
        if ik:
            self.frame_ids = spec.ik_frame_indices(self.model)
        self._lwa = at.ReferenceFrame.LOCAL_WORLD_ALIGNED
        self._rows = torch.tensor([3, 4, 5, 0, 1, 2], device=self.device)

    # Articulus's own layout is the canonical one; its q is (SE3 base, joints).
    def q_in(self, q):
        q = self.tensor(q)
        return (self.at.SE3.from_value(q[:, 0:7].contiguous()), q[:, 7:].contiguous())

    def q_out(self, q):
        base, joints = q
        return torch.cat([base.value, joints], dim=1).detach().cpu().double().numpy()

    @staticmethod
    def flatten_q(q):
        return [q[0].value, q[1]]

    def unflatten_q(self, tensors):
        return (self.at.SE3.from_value(tensors[0]), tensors[1])

    def v_in(self, v):
        return self.tensor(v)

    def v_out(self, v):
        return v.detach().cpu().double().numpy()

    def joints(self, q):
        return q[1]

    def integrate(self, q, v, dt):
        base, joints = q
        return (base @ self.at.SE3.exp(dt * v[:, 0:6]), joints + dt * v[:, 6:])

    def _configuration(self, q):
        base, joints = q
        config = self.at.Configuration(self.model)
        config[1] = base
        for k, body in enumerate(self.joint_bodies):
            config[body] = joints[:, k:k + 1]
        return config

    def forward_dynamics(self, q, v, tau):
        return self.at.aba(self.model, self._configuration(q), v, tau, threads=1,
                           workspace=self.workspace)

    def set_parameters(self, scale):
        mass = np.array([self.model.inertia(b).mass for b in range(self.model.num_bodies)])
        com = np.array([self.model.inertia(b).com for b in range(self.model.num_bodies)])
        rot = np.array([self.model.inertia(b).inertia_com for b in range(self.model.num_bodies)])
        full = np.concatenate([np.ones((self.robots, 1)), scale], axis=1)
        self.workspace = self.at.make_workspace(self.model, self.robots, device=self.device,
                                                threads=1)
        self.at.upload_inertias(self.workspace, self.tensor(full * mass),
                                self.tensor(np.broadcast_to(com, (self.robots,) + com.shape)),
                                self.tensor(full[:, :, None, None] * rot))

    def frames(self, q):
        config = self._configuration(q)
        rotation, position = self.at.frame_placement(self.model, config, self.frame_ids, threads=1)
        jacobians = torch.stack([
            self.at.frame_jacobian(self.model, config, frame, reference=self._lwa, threads=1)
            for frame in self.frame_ids], dim=1)
        return rotation, position, jacobians.index_select(2, self._rows)


class GridTorch(Library):
    name = "GRiD"

    def __init__(self, model_name, robots, precision, device, ik=False):
        super().__init__(model_name, robots, precision, device)
        import grid_rbd
        dtype = "float32" if precision == "float" else "float64"
        if ik:
            # Kinematics only, on a URDF whose leaf joints are the IK frames (spec.grid_ik_urdf).
            self.handle = grid_rbd.register_robot(
                f"problems-g1-ik-{dtype}", urdf_string=spec.grid_ik_urdf(), backend="torch",
                floating_base=True, dtype=dtype, max_batch_size=max(spec.ROBOTS),
                algorithm_list=GRID_IK_ALGORITHMS, enable_mujoco_kernels=False)
            self._jacobian = _grid_jacobian_function(self.handle)
        else:
            self.handle = grid_rbd.register_robot(
                f"problems-{model_name}-{dtype}", str(spec.URDFS[model_name]), backend="torch",
                floating_base=True, dtype=dtype, max_batch_size=max(spec.ROBOTS),
                algorithm_list=GRID_ALGORITHMS, enable_mujoco_kernels=False)
        self.base = PlainBase("xyzw")

    def q_in(self, q):
        return self.tensor(spec.q_to_grid(q))

    def q_out(self, q):
        return spec.q_from_grid(q.detach().cpu().double().numpy())

    def forward_dynamics(self, q, v, tau):
        return self.handle.forward_dynamics(q, v, tau)

    def frames(self, q):
        frames = self.handle.num_ees
        pose = self.handle.end_effector_pose(q).reshape(-1, frames, 6)
        # GRiD's pose is [xyz, rpy] with R = Rz(yaw) Ry(pitch) Rx(roll), its Jacobian d/dv of
        # that, columns in its tangent [v, omega, joints]; the rpy rows times the map from rpy
        # rates to the world angular velocity give the world-aligned angular rows.
        jacobian = self._jacobian(q).reshape(-1, frames, 6, q.shape[1] - 1)
        roll, pitch, yaw = pose[..., 3:].unbind(-1)
        cr, sr, cp, sp, cy, sy = (f(x) for x in (roll, pitch, yaw) for f in (torch.cos, torch.sin))
        zero, one = torch.zeros_like(roll), torch.ones_like(roll)
        shape = roll.shape + (3, 3)
        rotation = torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
                                sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
                                -sp, cp * sr, cp * cr], dim=-1).reshape(shape)
        rates = torch.stack([cy * cp, -sy, zero, sy * cp, cy, zero, -sp, zero, one],
                            dim=-1).reshape(shape)
        return rotation, pose[..., :3], torch.cat([jacobian[:, :, :3],
                                                  rates @ jacobian[:, :, 3:]], dim=2)


def _se3_ad_basis(dtype, device):
    """ad(e_k) for the basis of GRiD's base tangent [v, omega], (6, 6, 6)."""
    def skew(a):
        return torch.tensor([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    basis = []
    for k in range(6):
        w = torch.zeros(6)
        w[k] = 1.0
        ad = torch.zeros(6, 6)
        ad[:3, :3], ad[:3, 3:], ad[3:, 3:] = skew(w[3:]), skew(w[:3]), skew(w[3:])
        basis.append(ad)
    return torch.stack(basis).to(dtype=dtype, device=device)


def _grid_jacobian_function(handle):
    """GRiD's end-effector Jacobian as a differentiable function of q. Its gradient kernel is
    not differentiable, so the backward uses its Hessian H = d^2 f(q (+) v)/dv^2, which is the
    derivative of the Jacobian along the joints; along the floating base the Jacobian's
    derivative has one more term, from exp(w) exp(v) = exp(w + v + [w, v]/2 + ...):
    d/dw J e_i = H(e_i, w) + J [w, e_i] / 2 on the base columns i."""
    from grid_rbd._vjp_common import _configuration_cotangent
    layout = handle._base.configuration_layout

    class Jacobian(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q):
            jacobian = handle.end_effector_pose_gradient(q)
            ctx.save_for_backward(q, jacobian)
            return jacobian

        @staticmethod
        def backward(ctx, grad):
            q, jacobian = ctx.saved_tensors
            hessian = handle.end_effector_pose_hessian(q)
            tangent = (grad[..., None] * hessian).sum((1, 2))
            moment = jacobian[:, :, :6].transpose(1, 2) @ grad[:, :, :6]
            ad = _se3_ad_basis(q.dtype, q.device)
            tangent[:, :6] += 0.5 * (moment[:, None] * ad).sum((2, 3))
            return _configuration_cotangent(tangent, q, layout=layout)

    return Jacobian.apply


GRID_IK_ALGORITHMS = ["end_effector_pose", "end_effector_pose_gradient",
                      "end_effector_pose_hessian"]

GRID_ALGORITHMS = ["inverse_dynamics", "forward_dynamics", "aba", "crba", "minv",
                   "inverse_dynamics_gradient", "forward_dynamics_gradient", "end_effector_pose",
                   "end_effector_pose_gradient", "end_effector_pose_hessian"]


class BardTorch(Library):
    name = "Bard"

    def __init__(self, model_name, robots, precision, device, ik=False):
        super().__init__(model_name, robots, precision, device)
        import bard
        self.bard = bard
        self.model = bard.build_model_from_urdf(str(spec.URDFS[model_name]),
                                                floating_base=True).to(dtype=self.dtype,
                                                                       device=self.device)
        self.data = bard.create_data(self.model, max_batch_size=robots)
        self.base = PlainBase("wxyz")
        if ik:
            self.frame_ids = [self.model.get_frame_id(body) for body in spec.IK_BODIES]

    def q_in(self, q):
        return self.tensor(spec.q_to_pwxyz(q))

    def q_out(self, q):
        return spec.q_from_pwxyz(q.detach().cpu().double().numpy())

    def forward_dynamics(self, q, v, tau):
        self.bard.update_kinematics(self.model, self.data, q, v)
        return self.bard.aba(self.model, self.data, tau)

    def frames(self, q):
        self.bard.update_kinematics(self.model, self.data, q)
        rotations, positions, jacobians = [], [], []
        for frame in self.frame_ids:
            # Bard's "local" Jacobian is the frame's own; rotated by the frame's rotation it is
            # the world-aligned one (checked against Articulus; its "world" one is not that).
            jacobian, pose = self.bard.jacobian(self.model, self.data, frame,
                                                reference_frame="local", return_pose=True)
            # Bard returns views of buffers that its next call overwrites.
            jacobian, pose = jacobian.clone(), pose.clone()
            rotation = pose[:, :3, :3]
            rotations.append(rotation)
            positions.append(pose[:, :3, 3])
            jacobians.append(torch.cat([rotation @ jacobian[:, :3], rotation @ jacobian[:, 3:]],
                                       dim=1))
        return (torch.stack(rotations, 1), torch.stack(positions, 1), torch.stack(jacobians, 1))


LIBRARIES = {"articulus": ArticulusTorch, "grid": GridTorch, "bard": BardTorch}


# ---- problems -------------------------------------------------------------------------------


CAPTURE_MODE = "global"


class CudaGraph:
    """`fn` captured once on static copies of its inputs; a call copies the inputs in and
    replays it. The outputs are the graph's own tensors, overwritten by the next call."""

    def __init__(self, fn, inputs):
        self.static = [t.clone() for t in inputs]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                fn(*self.static)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, capture_error_mode=CAPTURE_MODE):
            self.outputs = fn(*self.static)

    def __call__(self, inputs):
        for static, tensor in zip(self.static, inputs):
            static.copy_(tensor)
        self.graph.replay()
        return self.outputs


class Problem:
    """Inputs on the library's layout, built untimed. `compute(*inputs())` is the work, a pure
    function of tensors returning a tuple of tensors; `run` is the timed unit, which on CUDA
    replays `compute` as a CUDA graph (captured in the untimed warmup) unless graphs are off,
    or capture fails, and then runs it eagerly."""

    graphs = True
    mode = "end-to-end"

    def run(self):
        inputs = self.inputs()
        if self.lib.device.type == "cuda" and self.graphs:
            if getattr(self, "_graph", None) is None:
                try:
                    self._graph = CudaGraph(self.compute, inputs)
                    self.mode = "cuda-graph"
                except Exception as error:
                    print(f"NOTE {self.lib.name}: CUDA graph capture failed, running eagerly "
                          f"({type(error).__name__}: {str(error)[:200]})", flush=True)
                    self.graphs = False
                    torch.cuda.synchronize()
            if self.graphs:
                result = self._graph(inputs)
                self.lib.synchronize()
                return result
        result = self.compute(*inputs)
        self.lib.synchronize()
        return result

    def __init__(self, library: Library, inputs: spec.Inputs, info: spec.ModelInfo):
        self.lib = library
        self.q0 = library.q_in(inputs.q)
        self.v0 = library.v_in(inputs.v) if inputs.v is not None else None
        self.kp = library.tensor(info.kp)
        self.kd = library.tensor(info.kd)
        self.target = (library.tensor(inputs.q_target) if inputs.q_target is not None else None)


class Simulation(Problem):
    def __init__(self, library, inputs, info):
        super().__init__(library, inputs, info)
        if inputs.scale is not None:
            library.set_parameters(inputs.scale)

    def inputs(self):
        return self.lib.flatten_q(self.q0) + [self.v0]

    @torch.no_grad()
    def compute(self, *inputs):
        lib, q, v = self.lib, self.lib.unflatten_q(inputs[:-1]), inputs[-1]
        for _ in range(spec.SIM_STEPS):
            tau = pd_torques(self.kp, self.kd, lib.joints(q), v[:, 6:], self.target)
            v = v + spec.DT * lib.forward_dynamics(q, v, tau)
            q = lib.integrate(q, v, spec.DT)
        return tuple(lib.flatten_q(q)) + (v,)

    def outputs(self, result):
        q, v = self.lib.unflatten_q(result[:-1]), result[-1]
        return {"q": self.lib.q_out(q), "v": self.lib.v_out(v)}


class Bptt(Problem):
    """Gradient descent on an open-loop torque sequence that tracks the joint target."""

    def loss_and_grad(self, q, v, u):
        lib = self.lib
        u = u.detach().requires_grad_(True)
        loss = 0.0
        for k in range(spec.BPTT_STEPS):
            tau = open_loop_torques(u[:, k])
            v = v + spec.DT * lib.forward_dynamics(q, v, tau)
            q = lib.integrate(q, v, spec.DT)
            loss = loss + ((lib.joints(q) - self.target) ** 2).sum()
        loss = loss / spec.BPTT_STEPS + spec.BPTT_EFFORT_WEIGHT * (u * u).sum()
        (grad,) = torch.autograd.grad(loss, u)
        return loss.detach(), grad

    def inputs(self):
        return self.lib.flatten_q(self.q0) + [self.v0]

    def compute(self, *inputs):
        q, v = self.lib.unflatten_q(inputs[:-1]), inputs[-1]
        u = torch.zeros(self.lib.robots, spec.BPTT_STEPS, self.target.shape[1],
                        dtype=self.lib.dtype, device=self.lib.device)
        losses = []
        for _ in range(spec.BPTT_ITERATIONS):
            loss, grad = self.loss_and_grad(q, v, u)
            u = u - spec.BPTT_LEARNING_RATE * grad
            losses.append(loss)
        return torch.stack(losses), u

    def outputs(self, result):
        losses, u = result
        return {"loss": losses.cpu().double().numpy(), "u": u.detach().cpu().double().numpy()}


def _batched_solve(matrix, rhs):
    """torch.linalg.solve without its singularity check (a host synchronization). Fewer than
    four systems take a cuSOLVER path that CUDA graphs cannot capture, so those are padded
    with identity systems whose solutions are dropped."""
    count = matrix.shape[0]
    if count < 4 and matrix.is_cuda:
        eye = torch.eye(matrix.shape[1], dtype=matrix.dtype, device=matrix.device)
        matrix = torch.cat([matrix, eye.expand(4 - count, -1, -1)])
        rhs = torch.cat([rhs, rhs.new_zeros((4 - count,) + rhs.shape[1:])])
    return torch.linalg.solve_ex(matrix, rhs).result[:count]


class InverseKinematics(Problem):
    """Unrolled damped least squares to the IK targets, then the gradient of the distance of
    the result to the configuration the targets came from, with respect to the targets."""

    backward = True

    def __init__(self, library, inputs, info):
        super().__init__(library, inputs, info)
        self.target_p = library.tensor(inputs.target_p)
        # The rotations are parameterized by rotation vectors, R_target = exp(theta) R_goal, at
        # theta = 0, so the gradient with respect to theta is the targets' rotation gradient.
        self.target_r = library.tensor(inputs.target_r)
        self.goal = library.tensor(inputs.q_goal[:, 7:])
        rows = 6 * len(spec.IK_BODIES)
        self.damping = spec.IK_DAMPING * torch.eye(rows, dtype=library.dtype, device=library.device)

    def solve(self, q, target_p, target_r):
        lib = self.lib
        for _ in range(spec.IK_ITERATIONS):
            rotation, position, jacobian = lib.frames(q)
            e_lin = target_p - position
            e_ang = _vee_skew_part(target_r @ rotation.transpose(-1, -2))
            error = torch.cat([e_lin, e_ang], dim=-1).flatten(1)
            jac = jacobian.flatten(1, 2)
            step = _batched_solve(jac @ jac.transpose(1, 2) + self.damping, error[..., None])
            q = lib.integrate(q, (jac.transpose(1, 2) @ step)[..., 0], 1.0)
        return q

    def inputs(self):
        return self.lib.flatten_q(self.q0) + [self.target_p, self.target_r]

    def compute(self, *inputs):
        lib = self.lib
        q0, target_p, target_r = lib.unflatten_q(inputs[:-2]), inputs[-2], inputs[-1]
        if not self.backward:
            with torch.no_grad():
                return tuple(lib.flatten_q(self.solve(q0, target_p, target_r)))
        target_p = target_p.detach().clone().requires_grad_(True)
        theta = torch.zeros_like(target_p).requires_grad_(True)
        q = self.solve(q0, target_p, _rotation_exp(theta) @ target_r)
        loss = ((lib.joints(q) - self.goal) ** 2).sum()
        grad_p, grad_theta = torch.autograd.grad(loss, (target_p, theta))
        return tuple(t.detach() for t in lib.flatten_q(q)) + (grad_p, grad_theta)

    def outputs(self, result):
        count = len(result) - (2 if self.backward else 0)
        q = self.lib.unflatten_q(result[:count])
        grad_p, grad_theta = (result[count], result[count + 1]) if self.backward else (None, None)
        out = {"q": self.lib.q_out(q)}
        if grad_p is not None:
            out["grad_p"] = grad_p.cpu().double().numpy()
            out["grad_theta"] = grad_theta.cpu().double().numpy()
        return out


PROBLEMS = {"sim": Simulation, "sim_dr": Simulation, "bptt": Bptt, "ik": InverseKinematics}


# ---- trajectory optimization ----------------------------------------------------------------


class _TorchTrajopt:
    mode = "end-to-end"

    def __init__(self, library, problem, inputs):
        self.lib, self.problem = library, problem
        host = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=library.dtype)
        # Host tensors in the library's layout; the timed run moves them to the device and back.
        self.q = host(library.q_in(inputs.q).cpu().numpy())
        self.v = host(spec.swap_base(inputs.v))
        other = inputs.tau if problem == "trajopt_fd" else inputs.a
        self.x = host(spec.swap_base(other))
        if library.device.type == "cuda":
            self.q, self.v, self.x = (t.pin_memory() for t in (self.q, self.v, self.x))

    def outputs(self, result):
        x, dq, dv, dx = (t.detach().double().cpu().numpy() for t in result)
        swap = spec.swap_tangent_matrix
        return {"x": spec.swap_base(x), "dq": swap(dq), "dv": swap(dv), "dx": swap(dx)}


class GridTrajopt(_TorchTrajopt):
    def __init__(self, problem, model_name, robots, precision, device, inputs, resident=False):
        super().__init__(GridTorch(model_name, robots, precision, device), problem, inputs)
        self.h = self.lib.handle
        self.resident = resident
        if resident:
            # Inputs already on the device, results left there.
            self.mode = "device-resident"
            self.device_inputs = tuple(t.to(self.lib.device) for t in (self.q, self.v, self.x))

    def run(self):
        dev = self.lib.device
        if self.resident:
            q, v, x = self.device_inputs
        else:
            q, v, x = (t.to(dev, non_blocking=True) for t in (self.q, self.v, self.x))
        nv = v.shape[1]
        if self.problem == "trajopt_fd":
            value = self.h.forward_dynamics(q, v, x)
            gradient = self.h.forward_dynamics_gradient(q, v, x)
            dx = self.h.minv(q)
        else:
            value = self.h.inverse_dynamics(q, v, x)
            gradient = self.h.inverse_dynamics_gradient(q, v, x)
            dx = self.h.crba(q)
        dx = dx.reshape(-1, nv, nv)
        result = (value, gradient[:, :, :nv], gradient[:, :, nv:], dx)
        if self.resident:
            torch.cuda.synchronize()
            return result
        return tuple(t.cpu() for t in result)


class BardTrajopt(_TorchTrajopt):
    """Bard has no analytical derivatives: dense Jacobians by reverse-mode autograd, one
    backward pass per output row (batched with vmap when Bard's ops allow it), with the
    configuration perturbed in the tangent space, q (+) delta."""

    def __init__(self, problem, model_name, robots, precision, device, inputs):
        super().__init__(BardTorch(model_name, robots, precision, device), problem, inputs)
        self.vmap = True

    def _value(self, q, delta, v, x):
        lib = self.lib
        q = lib.integrate(q, delta, 1.0)
        lib.bard.update_kinematics(lib.model, lib.data, q, v)
        if self.problem == "trajopt_fd":
            return lib.bard.aba(lib.model, lib.data, x)
        return lib.bard.rnea(lib.model, lib.data, x)

    def run(self):
        dev, lib = self.lib.device, self.lib
        q, v, x = (t.to(dev, non_blocking=True) for t in (self.q, self.v, self.x))
        nv = v.shape[1]
        delta = torch.zeros_like(v).requires_grad_(True)
        v, x = v.clone().requires_grad_(True), x.clone().requires_grad_(True)
        inputs = (delta, v, x) if self.problem == "trajopt_fd" else (delta, v)
        value = self._value(q, delta, v, x)
        basis = torch.eye(nv, dtype=value.dtype, device=dev)[:, None, :].expand(nv, *value.shape)
        grads = None
        if self.vmap:
            try:
                grads = torch.autograd.grad(value, inputs, basis, is_grads_batched=True,
                                            retain_graph=True)
            except Exception:
                self.vmap = False
        if grads is None:
            rows = [torch.autograd.grad(value, inputs, basis[i], retain_graph=True)
                    for i in range(nv)]
            grads = tuple(torch.stack([r[k] for r in rows]) for k in range(len(inputs)))
        jac = [g.permute(1, 0, 2) for g in grads]       # (B, rows, cols)
        if self.problem == "trajopt_fd":
            dq, dv, dx = jac
        else:
            dq, dv = jac
            with torch.no_grad():
                lib.bard.update_kinematics(lib.model, lib.data, q)
                dx = lib.bard.crba(lib.model, lib.data)
        return tuple(t.detach().cpu() for t in (value, dq, dv, dx))
