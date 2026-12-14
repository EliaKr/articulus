"""The problems in PyTorch, for Articulus (articulus.torch), GRiD (its torch handle) and Bard.

One implementation of each problem's loop (integrator, controller, solver, loss) runs on every
library; a library supplies only its dynamics and kinematics, in its own layout. Articulus keeps
a floating base as an `articulus.torch.SE3` and steps with its fused `step` (aba, then
integrate, one autograd node); the others keep it as plain tensors in their own quaternion
order, and every library integrates with the same map, the SE(3) exponential of the body twist
(Articulus's and Pinocchio's `integrate`). A fixed base integrates as q + dt v.

On CUDA a problem is timed in two modes: compute (inputs resident on the device, results left
there) and end-to-end (inputs copied from pinned host memory, results copied back).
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

    jq, jv = 7, 6

    def __init__(self, order: str):
        self.order = order

    def quat(self, q):
        quat = q[:, 3:7]
        return torch.roll(quat, 1, dims=-1) if self.order == "xyzw" else quat

    def assemble(self, p, quat, joints):
        if self.order == "xyzw":
            quat = torch.roll(quat, -1, dims=-1)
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


class FixedBase:
    """A fixed base: q and v are the joints (every joint revolute or prismatic)."""

    jq, jv = 0, 0

    @staticmethod
    def integrate(q, v, dt):
        return q + dt * v

    @staticmethod
    def joints(q):
        return q


def joint_torques(joints, jv):
    """tau of the joint torques `joints`, zero on a floating base."""
    if jv == 0:
        return joints
    return torch.cat([torch.zeros_like(joints[:, :jv]), joints], dim=1)


def _vee_skew_part(m):
    """vee of (m - m^T) / 2 for (..., 3, 3)."""
    return 0.5 * torch.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0],
                              m[..., 1, 0] - m[..., 0, 1]], dim=-1)


def _skew(w):
    zero = torch.zeros_like(w[..., 0])
    return torch.stack([torch.stack([zero, -w[..., 2], w[..., 1]], -1),
                        torch.stack([w[..., 2], zero, -w[..., 0]], -1),
                        torch.stack([-w[..., 1], w[..., 0], zero], -1)], -2)


def _rotation_exp(theta):
    """Rodrigues, (..., 3) -> (..., 3, 3), with the safe-argument guard of _se3_exp_increment."""
    angle2 = (theta * theta).sum(-1, keepdim=True)[..., None]
    small = angle2 < 1e-8
    safe2 = torch.where(small, torch.ones_like(angle2), angle2)
    angle = torch.sqrt(safe2)
    k = _skew(theta)
    a = torch.where(small, 1.0 - angle2 / 6.0, torch.sin(angle) / angle)
    b = torch.where(small, 0.5 - angle2 / 24.0, (1.0 - torch.cos(angle)) / safe2)
    eye = torch.eye(3, dtype=theta.dtype, device=theta.device)
    return eye + a * k + b * (k @ k)


# ---- libraries ------------------------------------------------------------------------------


class Library:
    """A library's dynamics and kinematics on its own layout. Subclasses set `base` (PlainBase
    or FixedBase) and, when their joints are not in Articulus's order, `perm` (perm[i] =
    Articulus's joint index of the library's joint i)."""

    name = ""
    perm = None
    swaps_base = True   # tangents [linear; angular] instead of Articulus's [angular; linear]
    angular_first = False   # frame Jacobians [angular; linear] instead of [linear; angular]

    def __init__(self, model_name: str, robots: int, precision: str, device: str,
                 floating: bool, info: spec.ModelInfo):
        self.model_name = model_name
        self.robots = robots
        self.floating = floating
        self.info = info
        self.dtype = torch.float32 if precision == "float" else torch.float64
        self.device = torch.device(device)

    def tensor(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=self.dtype, device=self.device)

    def set_perm(self, names):
        perm = spec.joint_order(self.info, names)
        self.perm = None if np.array_equal(perm, np.arange(len(perm))) else perm

    # joints along the last axis: Articulus's order <-> the library's
    def joints_in(self, x: np.ndarray) -> np.ndarray:
        return x if self.perm is None else x[..., self.perm]

    def joints_out(self, x: np.ndarray) -> np.ndarray:
        return x if self.perm is None else x[..., np.argsort(self.perm)]

    def _tangent_order(self):
        """index[i] = the canonical tangent coordinate of the library's coordinate i."""
        jv = self.base.jv
        perm = self.perm if self.perm is not None else np.arange(self.info.nv - jv)
        base = (np.r_[3:6, 0:3] if self.swaps_base else np.arange(6)) if jv else []
        return np.r_[base, jv + perm].astype(int)

    # canonical numpy <-> the library's tensors (untimed)
    def q_in(self, q):
        raise NotImplementedError

    def q_out(self, q) -> np.ndarray:
        raise NotImplementedError

    def v_in(self, v):
        return self.tensor(v[..., self._tangent_order()])

    def v_out(self, v) -> np.ndarray:
        out = np.empty(v.shape, dtype=np.float64)
        out[..., self._tangent_order()] = v.detach().cpu().double().numpy()
        return out

    def matrix_out(self, m) -> np.ndarray:
        """(..., nv, nv) in the library's tangent order -> the canonical one."""
        index = np.argsort(self._tangent_order())
        m = m.detach().cpu().double().numpy() if torch.is_tensor(m) else np.asarray(m, np.float64)
        return m[..., index, :][..., :, index]

    def joint_tensor(self, x):
        return self.tensor(self.joints_in(x))

    # q as a list of tensors and back (CUDA graphs capture tensors only)
    @staticmethod
    def flatten_q(q):
        return [q]

    def unflatten_q(self, tensors):
        return tensors[0]

    def joints(self, q):
        return self.base.joints(q)

    def integrate(self, q, v, dt):
        return self.base.integrate(q, v, dt)

    def forward_dynamics(self, q, v, tau):
        raise NotImplementedError

    def step(self, q, v, tau, dt):
        """One semi-implicit Euler step: (q_next, v_next)."""
        v = v + dt * self.forward_dynamics(q, v, tau)
        return self.integrate(q, v, dt), v

    def set_parameters(self, scale: np.ndarray) -> None:
        raise NotImplementedError(f"{self.name} has one inertia table per model, shared by every "
                                  "robot of a batch")

    def frames(self, q):
        """World rotations (B, F, 3, 3), positions (B, F, 3) and world-aligned Jacobians
        (B, F, 6, nv), rows [linear; angular], of the IK sites."""
        raise NotImplementedError

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()


class ArticulusTorch(Library):
    name = "Articulus"
    swaps_base = False
    angular_first = True

    def __init__(self, model_name, robots, precision, device, floating, info, sites=(),
                 contacts=False):
        super().__init__(model_name, robots, precision, device, floating, info)
        import articulus
        import articulus.torch as at
        self.articulus, self.at = articulus, at
        sites = spec.CONTACT_SITES[model_name] if contacts else sites
        self.model = spec.load_articulus(articulus, model_name, floating, precision, sites)
        self.base = PlainBase("wxyz") if floating else FixedBase()
        self.workspace = None
        self.frame_ids = spec.site_frames(self.model, sites)
        if contacts:
            from .native_impl import contact_kind
            kind = contact_kind(articulus, model_name)
            self.contacts = (articulus.ContactSet if precision == "double"
                             else articulus.ContactSet32)(
                self.model, [(frame, kind) for frame in self.frame_ids])
            self.settings = articulus.ConstraintSettings(Kd=spec.CONTACT_KD)
        self._lwa = articulus.ReferenceFrame.LOCAL_WORLD_ALIGNED

    # Articulus's own layout is the canonical one; a floating q is kept directly as a Configuration
    # so integrate / step / constrained_step / frames never split and re-concatenate blocks inside
    # the rollout loop.
    def _from_value(self, q):
        if not self.floating:
            return q
        return self.at.Configuration.from_blocks(
            self.model, self.at.SE3.from_value(q[:, 0:7].contiguous()), q[:, 7:].contiguous())

    def q_in(self, q):
        return self._from_value(self.tensor(q))

    def q_out(self, q):
        if self.floating:
            q = q.assemble()[0]
        return q.detach().cpu().double().numpy()

    def flatten_q(self, q):
        return [q.assemble()[0]] if self.floating else [q]

    def unflatten_q(self, tensors):
        return self._from_value(tensors[0])

    def joints(self, q):
        return q.blocks()[1] if self.floating else q

    def integrate(self, q, v, dt):
        return self.at.integrate(self.model, q, v, dt, threads=1, workspace=self.workspace)

    def forward_dynamics(self, q, v, tau):
        return self.at.aba(self.model, q, v, tau, threads=1, workspace=self.workspace)

    def step(self, q, v, tau, dt):
        return self.at.step(self.model, q, v, tau, dt, threads=1, workspace=self.workspace)

    def constrained_step(self, q, v, tau, dt, guess):
        return self.at.constrained_step(
            self.model, self.contacts, q, v, tau, dt,
            settings=self.settings, lambda_guess=guess, threads=1)

    def set_parameters(self, scale):
        bodies = range(self.model.num_bodies)
        mass = np.array([self.model.inertia(b).mass for b in bodies])
        com = np.array([self.model.inertia(b).com for b in bodies])
        rot = np.array([self.model.inertia(b).inertia_com for b in bodies])
        full = np.concatenate([np.ones((self.robots, 1)), scale], axis=1)
        self.workspace = self.at.make_workspace(self.model, self.robots, device=self.device,
                                                threads=1)
        self.at.upload_inertias(self.workspace, self.tensor(full * mass),
                                self.tensor(np.broadcast_to(com, (self.robots,) + com.shape)),
                                self.tensor(full[:, :, None, None] * rot))

    def frames(self, q):
        rotation, position = self.at.frame_placement(self.model, q, self.frame_ids, threads=1)
        jacobians = self.at.frame_jacobian(
            self.model, q, self.frame_ids, reference=self._lwa, threads=1)
        return rotation, position, jacobians


def _grid_environment():
    import os
    os.environ.setdefault("GRID_RBD_QUIET", "1")
    # GRiD reads ATen's C++ standard from torch's API include directory only; a system torch
    # keeps ATen elsewhere, so the detection falls back to C++17 and the build fails.
    os.environ.setdefault("GRID_RBD_CXX_STD", "c++20")
    # And a system glog must be told how it is consumed, or torch's headers do not build.
    os.environ.setdefault("NVCC_APPEND_FLAGS", "-DGLOG_USE_GLOG_EXPORT")


GRID_ALGORITHMS = ["inverse_dynamics", "forward_dynamics", "aba", "crba", "minv",
                   "inverse_dynamics_gradient", "forward_dynamics_gradient"]
GRID_IK_ALGORITHMS = ["end_effector_pose", "end_effector_pose_gradient",
                      "end_effector_pose_hessian"]


def grid_ik_targets(model_name):
    """GRiD's IK end effectors for a model's sites: (ee_joint_names, site placements on the
    end effectors' frames). GRiD's pose kernels take one named fixed joint, or every leaf
    moving joint; so a single site is its own fixed joint (Panda's flange), and several sites
    must each ride on a leaf joint's body (Go2's feet, G1's ankles and wrists), their
    placements applied after GRiD's poses. Talos's hand sites have finger joints below them:
    no GRiD target."""
    import xml.etree.ElementTree as ET
    sites = spec.IK_SITES[model_name]
    root = ET.parse(spec.URDFS[model_name]).getroot()
    joints = root.findall("joint")
    if len(sites) == 1:
        link = sites[0][0]
        joint = next(j for j in joints if j.find("child").get("link") == link)
        if joint.get("type") != "fixed" or sites[0][1] is not None:
            raise NotImplementedError(f"{model_name}: the IK site is not a fixed joint of its own")
        return [joint.get("name")], None
    moving_child = {j.find("child").get("link"): j.get("name") for j in joints
                    if j.get("type") != "fixed"}

    def has_moving_descendant(link):
        return any(j.get("type") != "fixed" or has_moving_descendant(j.find("child").get("link"))
                   for j in joints if j.find("parent").get("link") == link)

    targets, placements = [], []
    for site in sites:
        body, placement = spec.site_placement(model_name, site)
        if body not in moving_child or has_moving_descendant(body):
            raise NotImplementedError(
                f"{model_name}: GRiD's end effectors are its leaf joints (or one fixed joint); "
                f"the site {site[0]} rides on {body}, which has moving joints below it")
        targets.append(moving_child[body])
        placements.append(placement)
    return targets, np.stack(placements)


_GRID_HANDLES = {}


def release_grid_handles():
    """Drops the cached handles: each holds a context with device workspaces sized for the
    largest batch, so a process keeps only the current model's."""
    _GRID_HANDLES.clear()


def grid_handle(model_name, floating, precision, ik=False, backend="torch"):
    """GRiD's handle of a model, registered (compiled, or loaded from GRiD's cache) once and
    reused for every batch size until release_grid_handles."""
    key = (model_name, floating, precision, ik, backend)
    if key not in _GRID_HANDLES:
        _GRID_HANDLES[key] = _register_grid(model_name, floating, precision, ik, backend)
    return _GRID_HANDLES[key]


def _register_grid(model_name, floating, precision, ik, backend):
    import grid_rbd
    _grid_environment()
    dtype = "float32" if precision == "float" else "float64"
    base = "floating" if floating else "fixed"
    common = dict(backend=backend, floating_base=floating, dtype=dtype,
                  max_batch_size=max(spec.ROBOTS), enable_mujoco_kernels=False)
    capped = backend == "torch" and torch.cuda.is_available()
    if capped:
        # Reserve VRAM headroom so GRiD's install_device_pool leaves room for CUDA contexts,
        # streams, tensors, and CUDA graphs on 12 GB GPUs (e.g. talos float64).
        total = torch.cuda.get_device_properties(0).total_memory
        cap = min(0.85, max(0.5, (total - int(1.5 * 1024**3)) / total))
        torch.cuda.set_per_process_memory_fraction(cap)
    try:
        if ik:
            targets, _ = grid_ik_targets(model_name)
            if len(targets) == 1:
                common["ee_joint_names"] = targets
            return grid_rbd.register_robot(f"problems-{model_name}-{base}-ik-{dtype}",
                                           str(spec.URDFS[model_name]),
                                           algorithm_list=GRID_IK_ALGORITHMS, **common)
        return grid_rbd.register_robot(f"problems-{model_name}-{base}-{dtype}",
                                       str(spec.URDFS[model_name]), algorithm_list=GRID_ALGORITHMS,
                                       **common)
    finally:
        if capped:
            torch.cuda.set_per_process_memory_fraction(1.0)


def grid_joint_names(handle):
    joints = [j for j in handle.model_descriptor["joints"]
              if j["kind"] != "floating" and j["owns_coordinates"]]
    return [j["name"] for j in sorted(joints, key=lambda j: j["v_start"])]


class GridTorch(Library):
    name = "GRiD"

    def __init__(self, model_name, robots, precision, device, floating, info, ik=False):
        super().__init__(model_name, robots, precision, device, floating, info)
        self.handle = grid_handle(model_name, floating, precision, ik)
        self.set_perm(grid_joint_names(self.handle))
        if ik:
            self._jacobian = _grid_jacobian_function(self.handle, floating)
            targets, placements = grid_ik_targets(model_name)
            self.leaves, self.placements = None, None
            if placements is not None:
                meta = self.handle._base._meta   # the numpy handle under the torch one
                leaves = [meta["joint_names"][j] for j in meta["leaf_jids"]]
                self.leaves = torch.tensor([leaves.index(t) for t in targets],
                                           device=self.device)
                self.placements = self.tensor(placements)
        self.base = PlainBase("xyzw") if floating else FixedBase()

    def q_in(self, q):
        q = spec.q_to_grid(q, self.floating)
        jq = self.base.jq
        return self.tensor(np.concatenate([q[..., :jq], self.joints_in(q[..., jq:])], axis=-1))

    def q_out(self, q):
        q = q.detach().cpu().double().numpy()
        jq = self.base.jq
        q = np.concatenate([q[..., :jq], self.joints_out(q[..., jq:])], axis=-1)
        return spec.q_from_grid(q, self.floating)

    def forward_dynamics(self, q, v, tau):
        return self.handle.forward_dynamics(q, v, tau)

    def frames(self, q):
        frames = self.handle.num_ees
        nv = self.info.nv
        pose = self.handle.end_effector_pose(q).reshape(-1, frames, 6)
        # GRiD's pose is [xyz, rpy] with R = Rz(yaw) Ry(pitch) Rx(roll), its Jacobian d/dv of
        # that, columns in its tangent [v, omega, joints]; the rpy rows times the map from rpy
        # rates to the world angular velocity give the world-aligned angular rows.
        jacobian = self._jacobian(q).reshape(-1, frames, 6, nv)
        if self.leaves is not None:
            pose = pose.index_select(1, self.leaves)
            jacobian = jacobian.index_select(1, self.leaves)
        roll, pitch, yaw = pose[..., 3:].unbind(-1)
        cr, sr, cp, sp, cy, sy = (f(x) for x in (roll, pitch, yaw) for f in (torch.cos, torch.sin))
        zero, one = torch.zeros_like(roll), torch.ones_like(roll)
        shape = roll.shape + (3, 3)
        rotation = torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
                                sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
                                -sp, cp * sr, cp * cr], dim=-1).reshape(shape)
        rates = torch.stack([cy * cp, -sy, zero, sy * cp, cy, zero, -sp, zero, one],
                            dim=-1).reshape(shape)
        position, linear, angular = pose[..., :3], jacobian[:, :, :3], rates @ jacobian[:, :, 3:]
        if self.placements is not None:
            # The sites on the end effectors' bodies: R R_o, p + R o, and the linear rows of a
            # point at r = R o from the body origin, J_linear - [r]x J_angular.
            offset = rotation @ self.placements[:, :3, 3, None]
            rotation = rotation @ self.placements[:, :3, :3]
            position = position + offset[..., 0]
            linear = linear - _skew(offset[..., 0]) @ angular
        return rotation, position, torch.cat([linear, angular], dim=2)


_SE3_AD_BASIS_CACHE = {}


def _se3_ad_basis(dtype, device):
    """ad(e_k) for the basis of GRiD's base tangent [v, omega], (6, 6, 6), cached per (dtype, device)."""
    key = (dtype, device)
    cached = _SE3_AD_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    def skew(a):
        return torch.tensor([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    basis = []
    for k in range(6):
        w = torch.zeros(6)
        w[k] = 1.0
        ad = torch.zeros(6, 6)
        ad[:3, :3], ad[:3, 3:], ad[3:, 3:] = skew(w[3:]), skew(w[:3]), skew(w[3:])
        basis.append(ad)
    result = torch.stack(basis).to(dtype=dtype, device=device)
    _SE3_AD_BASIS_CACHE[key] = result
    return result


def _grid_jacobian_function(handle, floating):
    """GRiD's end-effector Jacobian as a differentiable function of q. Its gradient kernel is
    not differentiable, so the backward uses its Hessian H = d^2 f(q (+) v)/dv^2, which is the
    derivative of the Jacobian along the joints; along a floating base the Jacobian's
    derivative has one more term, from exp(w) exp(v) = exp(w + v + [w, v]/2 + ...):
    d/dw J e_i = H(e_i, w) + J [w, e_i] / 2 on the base columns i."""
    from grid_rbd._vjp_common import _configuration_cotangent
    layout = handle._base.configuration_layout

    class Jacobian(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q):
            jacobian = handle.end_effector_pose_gradient(q)
            if floating:
                ctx.save_for_backward(q, jacobian)
            else:
                ctx.save_for_backward(q)
            return jacobian

        @staticmethod
        def backward(ctx, grad):
            q = ctx.saved_tensors[0]
            hessian = handle.end_effector_pose_hessian(q)
            tangent = (grad[..., None] * hessian).sum((1, 2))
            if not floating:
                return tangent
            jacobian = ctx.saved_tensors[1]
            moment = jacobian[:, :, :6].transpose(1, 2) @ grad[:, :, :6]
            ad = _se3_ad_basis(q.dtype, q.device)
            tangent[:, :6] += 0.5 * (moment[:, None] * ad).sum((2, 3))
            return _configuration_cotangent(tangent, q, layout=layout)

    return Jacobian.apply


class BardTorch(Library):
    name = "Bard"

    def __init__(self, model_name, robots, precision, device, floating, info, ik=False,
                 compile_kinematics=False):
        super().__init__(model_name, robots, precision, device, floating, info)
        import bard
        if self.device.type == "cuda":
            # TorchScript's GPU fuser crashes on dual tensors inside Bard's quat_to_rotmat_fast
            # once profiling triggers fusion on floating-base models.
            torch._C._jit_override_can_fuse_on_gpu(False)
        self.bard = bard
        self.model = bard.build_model_from_urdf(str(spec.URDFS[model_name]),
                                                floating_base=floating).to(dtype=self.dtype,
                                                                           device=self.device)
        # Compile Bard's kinematics on CPU sim (matches bard_adapter.py); leave eager for IK
        # (autograd fails under compile) and trajopt (slows forward-mode JVP).
        if compile_kinematics and self.device.type == "cpu":
            self.model.enable_compilation(True)
        self.data = bard.create_data(self.model, max_batch_size=robots)
        self.set_perm(self.model.get_joint_names())
        self.base = PlainBase("wxyz") if floating else FixedBase()
        if ik:
            # Bard keeps the URDF's fixed links as frames; the IK sites have no offset of their
            # own.
            self.frame_ids = [self.model.get_frame_id(site[0]) for site in spec.IK_SITES[model_name]]

    def q_in(self, q):
        q = spec.q_to_pwxyz(q, self.floating)
        jq = self.base.jq
        return self.tensor(np.concatenate([q[..., :jq], self.joints_in(q[..., jq:])], axis=-1))

    def q_out(self, q):
        q = q.detach().cpu().double().numpy()
        jq = self.base.jq
        q = np.concatenate([q[..., :jq], self.joints_out(q[..., jq:])], axis=-1)
        return spec.q_from_pwxyz(q, self.floating)

    def forward_dynamics(self, q, v, tau, data=None):
        data = data if data is not None else self.data
        self.bard.update_kinematics(self.model, data, q, v)
        return self.bard.aba(self.model, data, tau)

    def inverse_dynamics(self, q, v, a, data=None):
        data = data if data is not None else self.data
        self.bard.update_kinematics(self.model, data, q, v)
        return self.bard.rnea(self.model, data, a)

    def mass_matrix(self, q):
        self.bard.update_kinematics(self.model, self.data, q, None)
        return self.bard.crba(self.model, self.data)

    def frames(self, q):
        self.bard.update_kinematics(self.model, self.data, q)
        rotations, positions, jacobians = [], [], []
        for frame in self.frame_ids:
            # Bard's "local" Jacobian is the frame's own; rotated by the frame's rotation it is
            # the world-aligned one (checked against Articulus; its "world" one is not that).
            jacobian, pose = self.bard.jacobian(self.model, self.data, frame,
                                                reference_frame="local", return_pose=True)
            # Bard returns views of buffers that its next call overwrites; both pose and jacobian
            # must be cloned because autograd saves jacobian for backward across frame iterations.
            jacobian, pose = jacobian.clone(), pose.clone()
            rotation = pose[:, :3, :3]
            rotations.append(rotation)
            positions.append(pose[:, :3, 3])
            jacobians.append(torch.cat([rotation @ jacobian[:, :3], rotation @ jacobian[:, 3:]],
                                       dim=1))
        return (torch.stack(rotations, 1), torch.stack(positions, 1), torch.stack(jacobians, 1))


LIBRARIES = {"articulus": ArticulusTorch, "grid": GridTorch, "bard": BardTorch}


def make_library(library, model_name, robots, precision, device, floating, info, problem):
    if library == "articulus":
        return ArticulusTorch(model_name, robots, precision, device, floating, info,
                              sites=spec.IK_SITES[model_name] if problem == "ik" else (),
                              contacts=problem == "sim_contacts")
    if library == "bard":
        return BardTorch(model_name, robots, precision, device, floating, info,
                         ik=problem == "ik", compile_kinematics=problem == "sim")
    return LIBRARIES[library](model_name, robots, precision, device, floating, info,
                              ik=problem == "ik")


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
        # Capture on the warm-up stream: Articulus caches CUDA workspaces per stream.
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode=CAPTURE_MODE):
            self.outputs = fn(*self.static)

    def __call__(self, inputs):
        for static, tensor in zip(self.static, inputs):
            static.copy_(tensor, non_blocking=True)
        self.graph.replay()
        return self.outputs


class Problem:
    """Inputs on the library's layout, built untimed. `compute(*inputs)` is the work, a pure
    function of tensors returning a tuple of tensors; `run(mode)` is the timed unit. On CUDA it
    replays `compute` as a CUDA graph (captured in the untimed warmup) unless graphs are off or
    capture fails, and then runs it eagerly; mode "end-to-end" copies the inputs in from pinned
    host tensors and the outputs back to the host, "compute" uses resident inputs and leaves
    the outputs on the device."""

    graphs = True

    def __init__(self, library: Library, inputs: spec.Inputs, info: spec.ModelInfo):
        self.lib = library
        self.q0 = library.q_in(inputs.q)
        self.v0 = library.v_in(inputs.v) if inputs.v is not None else None
        self.kp = library.joint_tensor(info.kp)
        self.kd = library.joint_tensor(info.kd)
        self.control_scale = library.joint_tensor(spec.BPTT_CONTROL_SCALE * info.inertia)
        self.target = (library.joint_tensor(inputs.q_target) if inputs.q_target is not None
                       else None)
        self._host = None
        self.graph_mode = None

    def host_inputs(self):
        if self._host is None:
            self._host = [t.cpu().pin_memory() for t in self.inputs()]
        return self._host

    def run(self, mode: str = "compute"):
        cuda = self.lib.device.type == "cuda"
        end_to_end = cuda and mode == "end-to-end"
        inputs = self.host_inputs() if end_to_end else self.inputs()
        if cuda and self.graphs:
            if getattr(self, "_graph", None) is None:
                try:
                    self._graph = CudaGraph(self.compute, self.inputs())
                    self.graph_mode = "cuda-graph"
                except Exception as error:
                    print(f"NOTE {self.lib.name}: CUDA graph capture failed, running eagerly "
                          f"({type(error).__name__}: {str(error)[:200]})", flush=True)
                    self.graphs = False
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                    torch.cuda.empty_cache()
            if self.graphs:
                result = self._graph(inputs)
                if end_to_end:
                    return tuple(t.cpu() for t in result)
                self.lib.synchronize()
                return result
        if end_to_end:
            inputs = [t.to(self.lib.device, non_blocking=True) for t in inputs]
        result = self.compute(*inputs)
        if end_to_end:
            return tuple(t.cpu() for t in result)
        self.lib.synchronize()
        return result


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
        jv = lib.base.jv
        for _ in range(spec.SIM_STEPS):
            tau = joint_torques(self.kp * (self.target - lib.joints(q)) - self.kd * v[:, jv:], jv)
            q, v = lib.step(q, v, tau, spec.DT)
        return tuple(lib.flatten_q(q)) + (v,)

    def outputs(self, result):
        q, v = self.lib.unflatten_q(result[:-1]), result[-1]
        return {"q": self.lib.q_out(q), "v": self.lib.v_out(v)}


class ContactSimulation(Problem):
    """sim_contacts: Articulus's constrained_step, warm-started from the previous forces."""

    def inputs(self):
        return self.lib.flatten_q(self.q0) + [self.v0]

    @torch.no_grad()
    def compute(self, *inputs):
        lib, q, v = self.lib, self.lib.unflatten_q(inputs[:-1]), inputs[-1]
        forces = torch.zeros(v.shape[0], lib.contacts.force_dimension, dtype=v.dtype,
                             device=v.device)
        for _ in range(spec.SIM_STEPS):
            tau = joint_torques(self.kp * (self.target - lib.joints(q)) - self.kd * v[:, 6:], 6)
            q, v, forces = lib.constrained_step(q, v, tau, spec.DT, forces)
        return tuple(lib.flatten_q(q)) + (v, forces)

    def outputs(self, result):
        q, v = self.lib.unflatten_q(result[:-2]), result[-2]
        return {"q": self.lib.q_out(q), "v": self.lib.v_out(v),
                "lambda": result[-1].cpu().double().numpy()}


class Bptt(Problem):
    """Gradient descent on an open-loop control sequence (spec.BPTT_CONTROL_SCALE) that tracks
    the joint target."""

    def loss_and_grad(self, q, v, u):
        lib = self.lib
        jv = lib.base.jv
        u = u.detach().requires_grad_(True)
        loss = 0.0
        for k in range(spec.BPTT_STEPS):
            q, v = lib.step(q, v, joint_torques(self.control_scale * u[:, k], jv), spec.DT)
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
        return {"loss": losses.cpu().double().numpy(),
                "u": self.lib.joints_out(u.detach().cpu().double().numpy())}


class _DlsStep(torch.autograd.Function):
    """Damped least-squares step dq = J^T (J J^T + lambda I)^(-1) e.

    Using the symmetry of A = J J^T + lambda I and the rank-1 structure of dA = -v y^T, the
    backward pass computes dJ = y (dq_bar - J^T v)^T - v dq^T with two batched matvecs and one
    triangular solve instead of two M x M @ M x nv cuBLAS batched GEMMs."""

    @staticmethod
    def forward(ctx, jac, error, damping):
        jac = jac.contiguous()
        count, rows, _ = jac.shape
        matrix = torch.bmm(jac, jac.transpose(1, 2)) + damping
        if count < 4 and matrix.is_cuda:
            pad = 4 - count
            eye = torch.eye(rows, dtype=matrix.dtype, device=matrix.device)
            matrix = torch.cat([matrix, eye.expand(pad, -1, -1)])
            rhs = torch.cat([error, error.new_zeros(pad, rows)])[..., None]
        else:
            rhs = error[..., None]
        lu, pivots, _ = torch.linalg.lu_factor_ex(matrix)
        y = torch.linalg.lu_solve(lu, pivots, rhs)[:count]
        dq = torch.bmm(jac.transpose(1, 2), y)[..., 0]
        ctx.save_for_backward(jac, lu, pivots, y, dq)
        ctx.count = count
        return dq

    @staticmethod
    def backward(ctx, dq_bar):
        jac, lu, pivots, y, dq = ctx.saved_tensors
        count = ctx.count
        y_bar = torch.bmm(jac, dq_bar[..., None])
        if count < 4 and jac.is_cuda:
            y_bar = torch.cat([y_bar, y_bar.new_zeros(4 - count, y_bar.shape[1], 1)])
            v = torch.linalg.lu_solve(lu, pivots, y_bar)[:count]
        else:
            v = torch.linalg.lu_solve(lu, pivots, y_bar)
        w = torch.bmm(jac.transpose(1, 2), v)[..., 0]
        jac_bar = y * (dq_bar - w).unsqueeze(1) - v * dq.unsqueeze(1)
        return jac_bar, v[..., 0], None


class InverseKinematics(Problem):
    """Unrolled damped least squares to the IK targets, then the gradient of the distance of
    the result to the configuration the targets came from, with respect to the targets."""

    def __init__(self, library, inputs, info):
        super().__init__(library, inputs, info)
        self.target_p = library.tensor(inputs.target_p)
        # The rotations are parameterized by rotation vectors, R_target = exp(theta) R_goal, at
        # theta = 0, so the gradient with respect to theta is the targets' rotation gradient.
        self.target_r = library.tensor(inputs.target_r)
        self.goal = library.joint_tensor(inputs.q_goal[:, info.jq:])
        rows = 6 * len(spec.IK_SITES[library.model_name])
        self.damping = spec.IK_DAMPING * torch.eye(rows, dtype=library.dtype, device=library.device)

    def solve(self, q, target_p, target_r):
        lib = self.lib
        for _ in range(spec.IK_ITERATIONS):
            rotation, position, jacobian = lib.frames(q)
            e_lin = target_p - position
            if rotation.is_cuda:
                # 0.5 * vee(T R^T - R T^T) = 0.5 * sum_k (R_{:,k} x T_{:,k}), avoiding transposed
                # 3x3 cuBLAS bmm in both forward and backward.
                e_ang = 0.5 * torch.linalg.cross(rotation, target_r, dim=-2).sum(dim=-1)
            else:
                e_ang = _vee_skew_part(target_r @ rotation.transpose(-1, -2))
            parts = (e_ang, e_lin) if lib.angular_first else (e_lin, e_ang)
            error = torch.cat(parts, dim=-1).flatten(1)
            jac = jacobian.flatten(1, 2)
            q = lib.integrate(q, _DlsStep.apply(jac, error, self.damping), 1.0)
        return q

    def inputs(self):
        return self.lib.flatten_q(self.q0) + [self.target_p, self.target_r]

    def compute(self, *inputs):
        lib = self.lib
        q0, target_p, target_r = lib.unflatten_q(inputs[:-2]), inputs[-2], inputs[-1]
        target_p = target_p.detach().clone().requires_grad_(True)
        theta = torch.zeros_like(target_p).requires_grad_(True)
        q = self.solve(q0, target_p, _rotation_exp(theta) @ target_r)
        loss = ((lib.joints(q) - self.goal) ** 2).sum()
        grad_p, grad_theta = torch.autograd.grad(loss, (target_p, theta))
        return tuple(t.detach() for t in lib.flatten_q(q)) + (grad_p, grad_theta)

    def outputs(self, result):
        q = self.lib.unflatten_q(result[:-2])
        return {"q": self.lib.q_out(q), "grad_p": result[-2].cpu().double().numpy(),
                "grad_theta": result[-1].cpu().double().numpy()}


PROBLEMS = {"sim": Simulation, "sim_dr": Simulation, "sim_contacts": ContactSimulation,
            "bptt": Bptt, "ik": InverseKinematics}


# ---- trajectory optimization ----------------------------------------------------------------


class _TorchTrajopt:
    """Inputs as pinned host tensors in the library's layout (end-to-end: every call moves them
    to the device and the results back) or as device tensors (compute: results left there)."""

    def __init__(self, library, problem, inputs, resident):
        self.lib, self.problem, self.resident = library, problem, resident
        self.mode = "compute" if resident or library.device.type == "cpu" else "end-to-end"
        other = inputs.tau if problem == "trajopt_fd" else inputs.a
        tensors = (library.q_in(inputs.q), library.v_in(inputs.v), library.v_in(other))
        if resident or library.device.type == "cpu":
            self.inputs = tensors
        else:
            self.inputs = tuple(t.cpu().pin_memory() for t in tensors)

    def place(self):
        if self.resident or self.lib.device.type == "cpu":
            return self.inputs
        return tuple(t.to(self.lib.device, non_blocking=True) for t in self.inputs)

    def finish(self, result):
        if self.mode == "end-to-end":
            return tuple(t.cpu() for t in result)
        self.lib.synchronize()
        return result

    def outputs(self, result):
        x, dq, dv, dx = result
        lib = self.lib
        return {"x": lib.v_out(x), "dq": lib.matrix_out(dq), "dv": lib.matrix_out(dv),
                "dx": lib.matrix_out(dx)}


class GridTrajopt(_TorchTrajopt):
    def __init__(self, problem, model_name, robots, precision, device, inputs, resident=False):
        floating = spec.floating_base(problem, model_name)
        info = spec.model_info(_articulus(), model_name, floating)
        super().__init__(GridTorch(model_name, robots, precision, device, floating, info),
                         problem, inputs, resident)
        self.h = self.lib.handle
        self._graph = None
        self.graph_mode = None
        if self.lib.device.type == "cuda":
            dev_in = (self.inputs if resident
                      else tuple(t.to(self.lib.device) for t in self.inputs))
            try:
                self._graph = CudaGraph(self._compute, dev_in)
                self.graph_mode = "cuda-graph"
            except Exception as error:
                print(f"NOTE GRiD {problem}: CUDA graph capture failed, eager "
                      f"({type(error).__name__})", flush=True)
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
                torch.cuda.empty_cache()

    @torch.no_grad()
    def _compute(self, q, v, x):
        if self.problem == "trajopt_fd":
            return (self.h.forward_dynamics(q, v, x),
                    self.h.forward_dynamics_gradient(q, v, x),
                    self.h.minv(q))
        return (self.h.inverse_dynamics(q, v, x),
                self.h.inverse_dynamics_gradient(q, v, x),
                self.h.crba(q))

    def run(self):
        if self._graph is not None:
            if self.mode == "compute":
                self._graph.graph.replay()
                self.lib.synchronize()
                return self._graph.outputs
            return self.finish(self._graph(self.inputs))
        q, v, x = self.place()
        return self.finish(self._compute(q, v, x))

    def canonical(self, result):
        value, gradient, dx = result
        nv = value.shape[1]
        dx = dx.reshape(-1, nv, nv)
        if self.problem == "trajopt_fd":
            # GRiD's minv fills the upper triangle.
            dx = torch.triu(dx) + torch.triu(dx, 1).transpose(1, 2)
        lib = self.lib
        return {
            "x": lib.v_out(value),
            "dq": lib.matrix_out(gradient[:, :, :nv]),
            "dv": lib.matrix_out(gradient[:, :, nv:]),
            "dx": lib.matrix_out(dx),
        }

    def outputs(self, result):
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.canonical(result).items()}


class BardTrajopt(_TorchTrajopt):
    """Bard has no analytical derivatives, and its reverse mode fails on its in-place updates:
    dense Jacobians by forward-mode autodiff (torch.func.jvp), stacking multiple tangent columns
    along the batch axis per JVP call with preallocated basis tangents, skipping q (+) delta when
    delta == 0, and reusing the primal output from JVP."""

    def __init__(self, problem, model_name, robots, precision, device, inputs, resident=False):
        floating = spec.floating_base(problem, model_name)
        info = spec.model_info(_articulus(), model_name, floating)
        super().__init__(BardTorch(model_name, robots, precision, device, floating, info),
                         problem, inputs, resident)
        lib = self.lib
        nv = lib.model.nv
        self._fd = problem == "trajopt_fd"
        max_jvp_batch = 2048 if lib.device.type == "cuda" else 512

        def make_plan(dims):
            total = sum(dims)
            chunk = max(1, min(total, max_jvp_batch // robots))
            plan = []
            for start in range(0, total, chunk):
                end = min(total, start + chunk)
                cols = end - start
                tangents = []
                offset = 0
                for dim in dims:
                    t = torch.zeros(cols, robots, dim, dtype=lib.dtype, device=lib.device)
                    lo = max(start, offset)
                    hi = min(end, offset + dim)
                    if lo < hi:
                        idx = torch.arange(lo, hi, device=lib.device)
                        t[idx - start, :, idx - offset] = 1.0
                    tangents.append(t.reshape(cols * robots, dim))
                    offset += dim
                plan.append((cols, tuple(tangents)))
            return plan

        self._q_plan = make_plan((nv,))
        self._q_zeros = [torch.zeros(cols * robots, nv, dtype=lib.dtype, device=lib.device)
                         for cols, _ in self._q_plan]
        self._vx_dims = (nv, nv) if self._fd else (nv,)
        self._vx_plan = make_plan(self._vx_dims)

    def run(self):
        lib = self.lib
        q, v, x = self.place()
        robots, nv = v.shape
        fd = self._fd

        def dyn(q_, v_, x_):
            data = lib.bard.create_data(lib.model, max_batch_size=q_.shape[0])
            return (lib.forward_dynamics(q_, v_, x_, data) if fd
                    else lib.inverse_dynamics(q_, v_, x_, data))

        # 1) d/dq via tangent perturbation q (+) delta (stacked columns along batch axis).
        q_pieces = []
        for (cols, (t_delta,)), zero_delta in zip(self._q_plan, self._q_zeros):
            q_c = q if cols == 1 else q.repeat(cols, 1)
            v_c = v if cols == 1 else v.repeat(cols, 1)
            x_c = x if cols == 1 else x.repeat(cols, 1)
            _, t_out = torch.func.jvp(
                lambda d_, _q=q_c, _v=v_c, _x=x_c: dyn(lib.integrate(_q, d_, 1.0), _v, _x),
                (zero_delta,), (t_delta,))
            q_pieces.append(t_out.view(cols, robots, nv).permute(1, 2, 0))
        dq = q_pieces[0] if len(q_pieces) == 1 else torch.cat(q_pieces, dim=-1)

        # 2) d/dv (and d/dtau for FD) directly at q (no integrate); reuse primal output.
        vx_pieces = []
        out = None
        for cols, tangents in self._vx_plan:
            q_c = q if cols == 1 else q.repeat(cols, 1)
            v_c = v if cols == 1 else v.repeat(cols, 1)
            x_c = x if cols == 1 else x.repeat(cols, 1)
            if fd:
                p_out, t_out = torch.func.jvp(
                    lambda v_, x_, _q=q_c: dyn(_q, v_, x_), (v_c, x_c), tangents)
            else:
                p_out, t_out = torch.func.jvp(
                    lambda v_, _q=q_c, _x=x_c: dyn(_q, v_, _x), (v_c,), tangents)
            if out is None:
                out = p_out[:robots]
            vx_pieces.append(t_out.view(cols, robots, nv).permute(1, 2, 0))
        vx_full = vx_pieces[0] if len(vx_pieces) == 1 else torch.cat(vx_pieces, dim=-1)
        blocks = [dq, *torch.split(vx_full, self._vx_dims, dim=-1)]

        if not fd:
            with torch.no_grad():
                blocks.append(lib.mass_matrix(q).clone())
        return self.finish((out, *blocks))


def _articulus():
    import articulus
    return articulus
