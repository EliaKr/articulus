"""The problems every library solves: sizes, constants, inputs, and the canonical layout.

Everything here is NumPy, batch first, float64, in Articulus's layout (the canonical one):
q = [qw qx qy qz, p, joints] and v = [omega; v] of the floating base in its own frame, then the
joints. Each library converts the inputs to its own layout once, before timing, and its outputs
back to this one, after timing, so that the checks compare like with like.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
URDFS = {
    "g1": ROOT / "assets" / "urdf" / "g1" / "g1_23dof.urdf",
    "go2": ROOT / "assets" / "urdf" / "go2" / "go2.urdf",
}
MODELS = ("g1", "go2")
ROBOTS = (1, 16, 32, 64, 128, 256, 1024, 2048, 4096)
PROBLEMS = ("sim", "sim_dr", "trajopt_fd", "trajopt_id", "bptt", "ik")

DT = 1.0e-3
SIM_STEPS = 100
# PD gains scaled by each joint's effective inertia at the neutral pose (G1's are as small as
# 1e-4 kg m^2): a 10 rad/s, critically damped loop that semi-implicit Euler at 1 ms keeps stable.
KP_PER_INERTIA = 100.0
KD_PER_INERTIA = 20.0
DR_RANGE = (0.8, 1.2)   # per-robot, per-body scale of the mass and the rotational inertia
BPTT_STEPS = 50
BPTT_ITERATIONS = 10
BPTT_LEARNING_RATE = 1.0e-2
BPTT_EFFORT_WEIGHT = 1.0e-4
IK_ITERATIONS = 20
IK_DAMPING = 1.0e-2
# Frames at the origins of these bodies (G1 only): the feet and the hands.
IK_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_roll_rubber_hand",
             "right_wrist_roll_rubber_hand")


def grid_ik_urdf() -> str:
    """G1's URDF for GRiD's IK handle: GRiD's end effectors are the leaf joints (its baked
    pose kernels take one named target, or every leaf), so every fixed joint goes (sensors,
    contact points: none moves the IK bodies) and each IK body gets a massless identity fixed
    child, Articulus's add_frame, which leaves exactly the four IK frames as leaves."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(URDFS["g1"].read_text())
    for joint in [j for j in root.findall("joint") if j.get("type") == "fixed"]:
        child = joint.find("child").get("link")
        root.remove(joint)
        root.remove(next(link for link in root.findall("link") if link.get("name") == child))
    for body in IK_BODIES:
        ET.SubElement(root, "link", name=f"ik_{body}")
        joint = ET.SubElement(root, "joint", name=f"ik_{body}_joint", type="fixed")
        ET.SubElement(joint, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(joint, "parent", link=body)
        ET.SubElement(joint, "child", link=f"ik_{body}")
    return ET.tostring(root, encoding="unicode")


def problem_models(problem: str) -> tuple[str, ...]:
    return ("g1",) if problem == "ik" else MODELS


@dataclass(frozen=True)
class ModelInfo:
    """What the input generators need from a model, read once from Articulus."""

    nq: int
    nv: int
    neutral: np.ndarray        # (nq,)
    lower: np.ndarray          # joint limits, (nv - 6,)
    upper: np.ndarray
    kp: np.ndarray             # (nv - 6,)
    kd: np.ndarray
    joint_names: tuple[str, ...]
    num_bodies: int            # bodies with inertia (Articulus's, root excluded)


def model_info(articulus, name: str) -> ModelInfo:
    model = load_articulus(articulus, name)
    neutral = np.asarray(articulus.neutral(model), dtype=np.float64)
    # The inertia a joint sees with every other joint free, 1 / (M^-1)_ii: smaller than M_ii.
    inertia = 1.0 / np.diag(np.linalg.inv(np.asarray(articulus.crba(model, neutral))))[6:]
    lower = np.asarray(model.lower_q_limits, dtype=np.float64)[7:]
    upper = np.asarray(model.upper_q_limits, dtype=np.float64)[7:]
    names = tuple(model.joint_name(body) for body in range(2, model.num_bodies))
    return ModelInfo(model.nq, model.nv, neutral, lower, upper, KP_PER_INERTIA * inertia,
                     KD_PER_INERTIA * inertia, names, model.num_bodies - 1)


def load_articulus(articulus, name: str, precision: str = "double", ik_frames: bool = False):
    model = articulus.load_urdf(str(URDFS[name]), free_floating_base=True)
    if ik_frames:
        for body in IK_BODIES:
            model.add_frame(f"ik::{body}", model.body_names.index(body), np.eye(4))
    return model if precision == "double" else model.to_float32()


def ik_frame_indices(model) -> list[int]:
    return [model.frame_index(f"ik::{body}") for body in IK_BODIES]


def _random_quaternions(rng, robots: int, spread: float) -> np.ndarray:
    """wxyz unit quaternions of rotations by up to `spread` radians about random axes."""
    axis = rng.normal(size=(robots, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = rng.uniform(0.0, spread, size=(robots, 1))
    return np.concatenate([np.cos(angle / 2), np.sin(angle / 2) * axis], axis=1)


def _joints(info: ModelInfo, rng, robots: int, spread: float) -> np.ndarray:
    joints = info.neutral[7:] + rng.uniform(-spread, spread, size=(robots, info.nv - 6))
    margin = 0.05 * (info.upper - info.lower)
    return np.clip(joints, info.lower + margin, info.upper - margin)


def random_configurations(info: ModelInfo, rng, robots: int, spread: float = 0.3) -> np.ndarray:
    base = np.concatenate([_random_quaternions(rng, robots, 0.5),
                           rng.uniform(-0.1, 0.1, size=(robots, 3))], axis=1)
    return np.concatenate([base, _joints(info, rng, robots, spread)], axis=1)


@dataclass(frozen=True)
class Inputs:
    """One problem instance, batch first, canonical layout. Unused fields are None."""

    q: np.ndarray | None = None          # initial (sim, bptt, ik) or knot (trajopt) configuration
    v: np.ndarray | None = None
    tau: np.ndarray | None = None        # trajopt_fd: knot torques
    a: np.ndarray | None = None          # trajopt_id: knot accelerations
    q_target: np.ndarray | None = None   # sim, bptt: PD / tracking target of the joints
    scale: np.ndarray | None = None      # sim_dr: (robots, bodies) inertia scales
    target_p: np.ndarray | None = None   # ik: (robots, frames, 3) world positions
    target_r: np.ndarray | None = None   # ik: (robots, frames, 3, 3) world rotations
    q_goal: np.ndarray | None = None     # ik: the configuration the targets came from


def make_inputs(articulus, problem: str, name: str, robots: int, seed: int = 1) -> Inputs:
    info = model_info(articulus, name)
    rng = np.random.default_rng([seed, robots, PROBLEMS.index(problem), MODELS.index(name)])
    if problem in ("sim", "sim_dr", "bptt"):
        q = random_configurations(info, rng, robots, 0.2)
        v = rng.uniform(-0.5, 0.5, size=(robots, info.nv))
        target = _joints(info, rng, robots, 0.3)
        scale = None
        if problem == "sim_dr":
            scale = rng.uniform(*DR_RANGE, size=(robots, info.num_bodies))
        return Inputs(q=q, v=v, q_target=target, scale=scale)
    if problem in ("trajopt_fd", "trajopt_id"):
        q = random_configurations(info, rng, robots)
        v = rng.uniform(-1.0, 1.0, size=(robots, info.nv))
        other = rng.uniform(-1.0, 1.0, size=(robots, info.nv))
        return Inputs(q=q, v=v, tau=other if problem == "trajopt_fd" else None,
                      a=other if problem == "trajopt_id" else None)
    if problem == "ik":
        model = load_articulus(articulus, name, ik_frames=True)
        goal = random_configurations(info, rng, robots)
        workspace = articulus.batch.BatchWorkspace(model, robots, threads=1)
        pose, _, _ = articulus.batch.frame_kinematics(
            workspace, np.ascontiguousarray(goal.T), ik_frame_indices(model))
        pose = np.moveaxis(np.asarray(pose), -1, 0)          # (robots, frames, 12)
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
#   GRiD       q [p, qx qy qz qw, j]   v [v, omega, j]   tau [f, n, j]   (Pinocchio LOCAL)
#   Bard       q [p, qw qx qy qz, j]   v [v, omega, j]   tau [f, n, j]
#   frax       q [p, qw qx qy qz, j]   v [R v, omega, j] tau [R f, n, j], base acceleration the
#              classical world one; the harness keeps frax's state in body variables and
#              converts at every dynamics call, inside the jitted program.


def swap_base(x: np.ndarray) -> np.ndarray:
    """[a(3), b(3), rest] <-> [b, a, rest] along the last axis (tangent vectors)."""
    return np.concatenate([x[..., 3:6], x[..., 0:3], x[..., 6:]], axis=-1)


def q_to_grid(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[..., 4:7], q[..., 1:4], q[..., 0:1], q[..., 7:]], axis=-1)


def q_from_grid(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[..., 6:7], q[..., 3:6], q[..., 0:3], q[..., 7:]], axis=-1)


def q_to_pwxyz(q: np.ndarray) -> np.ndarray:
    """Bard and frax: [p, qw qx qy qz, j]."""
    return np.concatenate([q[..., 4:7], q[..., 0:4], q[..., 7:]], axis=-1)


def q_from_pwxyz(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[..., 3:7], q[..., 0:3], q[..., 7:]], axis=-1)


def swap_tangent_matrix(m: np.ndarray, rows: bool = True, cols: bool = True) -> np.ndarray:
    """Applies swap_base to the rows and/or columns of (..., nv, nv) matrices."""
    order = np.r_[3:6, 0:3, 6:m.shape[-1]]
    if rows:
        m = m[..., order, :]
    if cols:
        m = m[..., :, order]
    return m
