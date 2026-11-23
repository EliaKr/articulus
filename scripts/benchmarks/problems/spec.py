"""The problems every library solves: sizes, constants, inputs, and the canonical layout.

Everything here is NumPy, batch first, float64, in Articulus's layout (the canonical one):
q = [qw qx qy qz, p, joints] and v = [omega; v] of a floating base in its own frame, then the
joints in Articulus's order; a fixed-base model's q and v are its joints. Each library converts
the inputs to its own layout once, before timing, and its outputs back to this one, after
timing, so that the checks compare like with like.

The base of a problem's model is the problem's (`floating_base`): the simulations without
contacts and BPTT fix every robot's base, the contact simulation floats it, and the trajectory
optimization and IK use the robot's own (Panda fixed, the legged robots floating).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
# Panda and Talos are the mimic-less copies (strip_mimic.py) every library loads.
URDFS = {
    "panda": ROOT / "assets" / "urdf" / "panda" / "panda_no_mimic.urdf",
    "go2": ROOT / "assets" / "urdf" / "go2" / "go2.urdf",
    "g1": ROOT / "assets" / "urdf" / "g1" / "g1_23dof.urdf",
    "talos": ROOT / "assets" / "urdf" / "talos" / "talos_no_mimic.urdf",
}
MODELS = ("panda", "go2", "g1", "talos")
ROBOTS = (1, 16, 64, 128, 200, 512, 1024, 2000, 4096)
PROBLEMS = ("sim", "sim_contacts", "sim_dr", "trajopt_fd", "trajopt_id", "bptt", "ik")

DT = 1.0e-3
SIM_STEPS = 200
# PD gains scaled by each joint's effective inertia at the neutral pose (G1's are as small as
# 1e-4 kg m^2): a 10 rad/s, critically damped loop that semi-implicit Euler at 1 ms keeps stable.
KP_PER_INERTIA = 100.0
KD_PER_INERTIA = 20.0
DR_RANGE = (0.8, 1.2)   # per-robot, per-body scale of the mass and the rotational inertia
# The contact simulation's Baumgarte velocity term (contact accelerations -Kd times the contact
# velocities); no position term, so no reference placements.
CONTACT_KD = 20.0
# BPTT optimizes an open-loop control sequence u in radians: the joint displacement each control
# would cause over the horizon T, tau = inertia * u / T^2 (each joint's effective inertia), so
# that one O(1) learning rate suits every joint and robot (inertias from Talos's fingers to its
# hips differ by orders of magnitude).
BPTT_STEPS = 50
BPTT_ITERATIONS = 10
BPTT_LEARNING_RATE = 5.0
BPTT_EFFORT_WEIGHT = 1.0e-2
BPTT_CONTROL_SCALE = 1.0 / (BPTT_STEPS * DT) ** 2   # tau = inertia * BPTT_CONTROL_SCALE * u
IK_ITERATIONS = 20
IK_DAMPING = 1.0e-2

# Sites: a URDF link and an optional placement on it (xyz, identity rotation). A site on a link
# that a fixed joint attaches is resolved to the moving body it rides on (`site_placement`).
IK_SITES = {
    "panda": (("panda_ee", None),),
    "go2": tuple((f"{leg}_foot", None) for leg in ("FL", "FR", "RL", "RR")),
    "g1": (("left_ankle_roll_link", None), ("right_ankle_roll_link", None),
           ("left_wrist_roll_rubber_hand", None), ("right_wrist_roll_rubber_hand", None)),
    "talos": (("left_sole_link", None), ("right_sole_link", None),
              ("gripper_left_base_link", None), ("gripper_right_base_link", None)),
}
# The contact simulation's contacts, those of the C++ benchmarks (support/models.hpp
# add_benchmark_contacts): Go2's four feet as points, the humanoids' soles as 6D contacts.
CONTACT_SITES = {
    "go2": tuple((f"{leg}_foot", None) for leg in ("FL", "FR", "RL", "RR")),
    "g1": (("left_ankle_roll_link", (0.035, 0.0, -0.03)),
           ("right_ankle_roll_link", (0.035, 0.0, -0.03))),
    "talos": (("left_sole_link", None), ("right_sole_link", None)),
}
CONTACT_KIND = {"go2": "point", "g1": "wrench", "talos": "wrench"}


def problem_models(problem: str) -> tuple[str, ...]:
    return tuple(CONTACT_SITES) if problem == "sim_contacts" else MODELS


def floating_base(problem: str, model: str) -> bool:
    if problem == "sim_contacts":
        return True
    if problem in ("sim", "sim_dr", "bptt"):
        return False
    return model != "panda"


# ---- sites ----------------------------------------------------------------------------------


def _origin(element) -> np.ndarray:
    """A URDF <origin> as a 4x4 transform, R = Rz(yaw) Ry(pitch) Rx(roll)."""
    transform = np.eye(4)
    if element is None:
        return transform
    roll, pitch, yaw = (float(x) for x in element.get("rpy", "0 0 0").split())
    transform[:3, 3] = [float(x) for x in element.get("xyz", "0 0 0").split()]
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    transform[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                         [-sp, cp * sr, cp * cr]]
    return transform


@lru_cache(maxsize=None)
def _urdf_joints(model: str) -> dict[str, tuple[str, str, np.ndarray]]:
    """child link -> (joint type, parent link, origin) of every joint of the URDF."""
    root = ET.parse(URDFS[model]).getroot()
    return {joint.find("child").get("link"): (joint.get("type"), joint.find("parent").get("link"),
                                              _origin(joint.find("origin")))
            for joint in root.findall("joint")}


def site_placement(model: str, site) -> tuple[str, np.ndarray]:
    """(moving body link, 4x4 placement of the site in that body's frame): the fixed joints
    between the site's link and the first link a moving joint carries (or the root) composed."""
    link, offset = site
    placement = np.eye(4)
    if offset is not None:
        placement[:3, 3] = offset
    joints = _urdf_joints(model)
    while link in joints and joints[link][0] == "fixed":
        _, parent, origin = joints[link]
        placement = origin @ placement
        link = parent
    return link, placement


def site_name(site) -> str:
    return f"site::{site[0]}"


def add_articulus_sites(model, name: str, sites) -> list[int]:
    """Articulus frames at the sites, added to `model`; their indices."""
    frames = []
    for site in sites:
        body, placement = site_placement(name, site)
        frames.append(model.add_frame(site_name(site), model.body_names.index(body),
                                      np.ascontiguousarray(placement)))
    return frames


# ---- models ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelInfo:
    """What the input generators and the libraries need from a model, read once from Articulus."""

    nq: int
    nv: int
    floating: bool
    neutral: np.ndarray        # (nq,): go2 standing, the others Articulus's neutral
    lower: np.ndarray          # joint limits, (joints,)
    upper: np.ndarray
    inertia: np.ndarray        # (joints,): each joint's effective inertia at the neutral pose
    kp: np.ndarray             # (joints,)
    kd: np.ndarray
    joint_names: tuple[str, ...]   # Articulus's order
    num_bodies: int            # bodies with inertia (Articulus's, root excluded)

    @property
    def jq(self) -> int:
        """Where the joints start in q."""
        return 7 if self.floating else 0

    @property
    def jv(self) -> int:
        """Where the joints start in v."""
        return 6 if self.floating else 0


def standing(model, name: str, neutral: np.ndarray) -> np.ndarray:
    """Go2's standing pose of the C++ benchmarks (support/state.hpp); the others' neutral."""
    if name != "go2":
        return neutral
    q = neutral.copy()
    if model.nq != model.nv:
        q[6] = 0.35
    for leg in ("FL", "FR", "RL", "RR"):
        for joint, value in (("hip", 0.0), ("thigh", 0.8), ("calf", -1.5)):
            q[model.q_index[model.body_index(f"{leg}_{joint}")]] = value
    return q


@lru_cache(maxsize=None)
def _model_info(articulus, name: str, floating: bool) -> ModelInfo:
    model = load_articulus(articulus, name, floating)
    jq, jv = (7, 6) if floating else (0, 0)
    neutral = standing(model, name, np.asarray(articulus.neutral(model), dtype=np.float64))
    # The inertia a joint sees with every other joint free, 1 / (M^-1)_ii: smaller than M_ii.
    inertia = 1.0 / np.diag(np.linalg.inv(np.asarray(articulus.crba(model, neutral))))[jv:]
    lower = np.asarray(model.lower_q_limits, dtype=np.float64)[jq:]
    upper = np.asarray(model.upper_q_limits, dtype=np.float64)[jq:]
    names = tuple(model.joint_name(body) for body in range(1, model.num_bodies)
                  if model.v_index[body] >= jv)
    return ModelInfo(model.nq, model.nv, floating, neutral, lower, upper, inertia,
                     KP_PER_INERTIA * inertia, KD_PER_INERTIA * inertia, names,
                     model.num_bodies - 1)


def model_info(articulus, name: str, floating: bool) -> ModelInfo:
    return _model_info(articulus, name, floating)


def load_articulus(articulus, name: str, floating: bool, precision: str = "double",
                   sites=()):
    """Articulus's model, with frames at `sites` (site_name names them)."""
    model = articulus.load_urdf(str(URDFS[name]), free_floating_base=floating)
    add_articulus_sites(model, name, sites)
    return model if precision == "double" else model.to_float32()


def site_frames(model, sites) -> list[int]:
    return [model.frame_index(site_name(site)) for site in sites]


# ---- inputs ---------------------------------------------------------------------------------


def _random_quaternions(rng, robots: int, spread: float) -> np.ndarray:
    """wxyz unit quaternions of rotations by up to `spread` radians about random axes."""
    axis = rng.normal(size=(robots, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = rng.uniform(0.0, spread, size=(robots, 1))
    return np.concatenate([np.cos(angle / 2), np.sin(angle / 2) * axis], axis=1)


def _joints(info: ModelInfo, rng, robots: int, spread: float) -> np.ndarray:
    joints = info.neutral[info.jq:] + rng.uniform(-spread, spread, size=(robots, info.nv - info.jv))
    margin = 0.05 * (info.upper - info.lower)
    return np.clip(joints, info.lower + margin, info.upper - margin)


def random_configurations(info: ModelInfo, rng, robots: int, spread: float = 0.3,
                          base_spread: float = 0.5) -> np.ndarray:
    joints = _joints(info, rng, robots, spread)
    if not info.floating:
        return joints
    base = np.concatenate([_random_quaternions(rng, robots, base_spread),
                           info.neutral[4:7] + rng.uniform(-0.1, 0.1, size=(robots, 3))], axis=1)
    return np.concatenate([base, joints], axis=1)


@dataclass(frozen=True)
class Inputs:
    """One problem instance, batch first, canonical layout. Unused fields are None."""

    q: np.ndarray | None = None          # initial (sims, bptt, ik) or knot (trajopt) configuration
    v: np.ndarray | None = None
    tau: np.ndarray | None = None        # trajopt_fd: knot torques
    a: np.ndarray | None = None          # trajopt_id: knot accelerations
    q_target: np.ndarray | None = None   # sims, bptt: PD / tracking target of the joints
    scale: np.ndarray | None = None      # sim_dr: (robots, bodies) inertia scales
    target_p: np.ndarray | None = None   # ik: (robots, frames, 3) world positions
    target_r: np.ndarray | None = None   # ik: (robots, frames, 3, 3) world rotations
    q_goal: np.ndarray | None = None     # ik: the configuration the targets came from


def make_inputs(articulus, problem: str, name: str, robots: int, seed: int = 1) -> Inputs:
    floating = floating_base(problem, name)
    info = model_info(articulus, name, floating)
    rng = np.random.default_rng([seed, robots, PROBLEMS.index(problem), MODELS.index(name)])
    if problem in ("sim", "sim_dr", "bptt"):
        q = random_configurations(info, rng, robots, 0.2)
        v = rng.uniform(-0.5, 0.5, size=(robots, info.nv))
        target = _joints(info, rng, robots, 0.3)
        scale = None
        if problem == "sim_dr":
            scale = rng.uniform(*DR_RANGE, size=(robots, info.num_bodies))
        return Inputs(q=q, v=v, q_target=target, scale=scale)
    if problem == "sim_contacts":
        # Standing with the joints perturbed and at rest: the contacts hold the feet where the
        # initial configuration puts them, and the PD loop moves the joints to the target.
        q = np.repeat(info.neutral[None], robots, axis=0)
        q[:, 7:] = _joints(info, rng, robots, 0.1)
        v = np.zeros((robots, info.nv))
        target = _joints(info, rng, robots, 0.1)
        return Inputs(q=q, v=v, q_target=target)
    if problem in ("trajopt_fd", "trajopt_id"):
        q = random_configurations(info, rng, robots)
        v = rng.uniform(-1.0, 1.0, size=(robots, info.nv))
        other = rng.uniform(-1.0, 1.0, size=(robots, info.nv))
        return Inputs(q=q, v=v, tau=other if problem == "trajopt_fd" else None,
                      a=other if problem == "trajopt_id" else None)
    if problem == "ik":
        model = load_articulus(articulus, name, floating, sites=IK_SITES[name])
        goal = random_configurations(info, rng, robots)
        workspace = articulus.batch.BatchWorkspace(model, robots, threads=1)
        pose, _, _ = articulus.batch.frame_kinematics(
            workspace, np.ascontiguousarray(goal), site_frames(model, IK_SITES[name]))
        pose = np.asarray(pose)                              # (robots, frames, 12)
        r = pose[..., :9].reshape(robots, -1, 3, 3)
        p = pose[..., 9:]
        start = np.repeat(info.neutral[None], robots, axis=0)
        return Inputs(q=start, target_p=p, target_r=r, q_goal=goal)
    raise ValueError(problem)


# ---- layouts --------------------------------------------------------------------------------
#
# Floating-base layouts, read from each library and checked against Articulus at random poses
# (body frame unless noted):
#   Articulus  q [qw qx qy qz, p, j]   v [omega, v, j]   tau [n, f, j]
#   Pinocchio  q [p, qx qy qz qw, j]   v [v, omega, j]   tau [f, n, j]   (LOCAL)
#   GRiD       q [p, qx qy qz qw, j]   v [v, omega, j]   tau [f, n, j]   (Pinocchio LOCAL)
#   Bard       q [p, qw qx qy qz, j]   v [v, omega, j]   tau [f, n, j]
#   frax       q [p, qw qx qy qz, j]   v [R v, omega, j] tau [R f, n, j], base acceleration the
#              classical world one; the harness keeps frax's state in body variables and
#              converts at every dynamics call, inside the jitted program.
# The joints follow each library's own order where it differs from Articulus's (Pinocchio and
# Bard on Talos): `joint_order` maps them by name. Every function here is the identity on a
# fixed-base model's base part (it has none) when called with floating=False.


def swap_base(x: np.ndarray, floating: bool = True) -> np.ndarray:
    """[a(3), b(3), rest] <-> [b, a, rest] along the last axis (tangent vectors)."""
    if not floating:
        return x
    return np.concatenate([x[..., 3:6], x[..., 0:3], x[..., 6:]], axis=-1)


def q_to_grid(q: np.ndarray, floating: bool = True) -> np.ndarray:
    if not floating:
        return q
    return np.concatenate([q[..., 4:7], q[..., 1:4], q[..., 0:1], q[..., 7:]], axis=-1)


def q_from_grid(q: np.ndarray, floating: bool = True) -> np.ndarray:
    if not floating:
        return q
    return np.concatenate([q[..., 6:7], q[..., 3:6], q[..., 0:3], q[..., 7:]], axis=-1)


def q_to_pwxyz(q: np.ndarray, floating: bool = True) -> np.ndarray:
    """Bard and frax: [p, qw qx qy qz, j]."""
    if not floating:
        return q
    return np.concatenate([q[..., 4:7], q[..., 0:4], q[..., 7:]], axis=-1)


def q_from_pwxyz(q: np.ndarray, floating: bool = True) -> np.ndarray:
    if not floating:
        return q
    return np.concatenate([q[..., 3:7], q[..., 0:3], q[..., 7:]], axis=-1)


def swap_tangent_matrix(m: np.ndarray, rows: bool = True, cols: bool = True,
                        floating: bool = True) -> np.ndarray:
    """Applies swap_base to the rows and/or columns of (..., nv, nv) matrices."""
    if not floating:
        return m
    order = np.r_[3:6, 0:3, 6:m.shape[-1]]
    if rows:
        m = m[..., order, :]
    if cols:
        m = m[..., :, order]
    return m


def joint_order(info: ModelInfo, names) -> np.ndarray:
    """perm[i] = Articulus's joint index (among the joints) of a library's joint i, given the
    library's joint names in its order."""
    index = {name: i for i, name in enumerate(info.joint_names)}
    return np.array([index[name] for name in names])
