"""Shared helpers of the Python examples: command line, robot loading, the optional browser viewer and a
small pass/fail report. The examples themselves only use the public `articulus` API."""
import argparse
import os
import pathlib
import sys
import time

import numpy as np

import articulus as arti

ASSET_DIR = pathlib.Path(
    os.environ.get("ARTICULUS_ASSET_DIR", pathlib.Path(__file__).resolve().parents[2] / "assets")
) / "urdf"
ASSETS = {"a1": "a1/a1.urdf", "g1": "g1/g1_23dof.urdf", "go2": "go2/go2.urdf", "panda": "panda/panda.urdf",
          "talos": "talos/talos.urdf"}


def parse_args(description, robots=("go2",), seconds=6.0, dt=None, options=()):
    """The common options (--robot, --seconds, --viewer, --port, --wait) plus the example's own:
    `robots` lists the robots the example supports (the first is the default; each example is written for
    specific ones: joint names, the payload link, ...); `options` is a sequence of (name, type_or_'flag', default, help)."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--robot", default=robots[0], choices=list(robots))
    parser.add_argument("--seconds", type=float, default=seconds)
    if dt is not None:
        parser.add_argument("--dt", type=float, default=dt, help="simulation time step [s]")
    parser.add_argument("--viewer", action="store_true", help="watch it in a browser, in real time")
    parser.add_argument("--collision", action="store_true", help="with --viewer: show the collision geometry")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--wait", type=float, default=20.0, help="seconds to wait for a browser tab to connect")
    for name, kind, default, text in options:
        if kind == "flag":
            parser.add_argument("--" + name, action="store_true", help=text)
        else:
            parser.add_argument("--" + name, type=kind, default=default, help=text)
    return parser.parse_args()


class Robot:
    def __init__(self, name, model, urdf_path):
        self.name, self.model, self.urdf_path = name, model, urdf_path


def load_robot(name, free_floating_base):
    """Fixed links are merged (they stay available as frames); mimic joints are enforced."""
    path = str(ASSET_DIR / ASSETS[name])
    model = arti.load_urdf(path, constrain_mimic_joints=True, free_floating_base=free_floating_base)
    return Robot(name, model, path)


def default_frame(robot):
    """A frame worth looking at on each bundled robot: the end effector, a foot, or a head."""
    return {"panda": "panda_ee", "g1": "head_link", "talos": "left_sole_link"}.get(robot, "FL_foot")


def coordinate_of(model, body):
    return int(model.q_index[model.body_index(body)])


class Display:
    """With --viewer the example serves the robot to a browser and runs in real time; otherwise show() does
    nothing and the example runs as fast as possible. show() is cheap to call every simulation step."""

    def __init__(self, robot, args):
        self.viewer = None
        self.last_shown = -1.0
        if not args.viewer:
            return
        if arti.viz is None:
            sys.exit("this build of articulus has no viewer (build with ARTICULUS_BUILD_VIEWER=ON)")
        self.viewer = arti.viz.Viewer(robot.model, robot.urdf_path, collision=args.collision, port=args.port)
        print(f"Viewer: open {self.viewer.url} in a browser (waiting up to {args.wait:g} s for a tab to connect)")
        deadline = time.monotonic() + args.wait
        while self.viewer.connected_clients == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        if self.viewer.connected_clients > 0:   # stall until the page has loaded every mesh
            print("Viewer: tab connected, waiting for its meshes to load...")
            if not self.viewer.wait_until_loaded(60.0):
                print("Viewer: the page did not finish loading; continuing")
        self.start = time.monotonic()

    @property
    def enabled(self):
        return self.viewer is not None

    def show(self, t, q):
        """Show configuration q at simulation time t (at most 60 frames per second), sleeping so that the
        simulation runs in real time."""
        if self.viewer is None or t - self.last_shown < 1.0 / 60.0:
            return
        self.last_shown = t
        self.viewer.update(q)
        delay = self.start + t - time.monotonic()
        if delay > 0:
            time.sleep(delay)


class Report:
    """The examples verify their own results (a non-zero exit status means one failed), so they double as
    integration tests."""

    def __init__(self):
        self.failures = 0

    def check(self, ok, what):
        print(f"  [{' ok ' if ok else 'FAIL'}] {what}")
        self.failures += 0 if ok else 1

    def small(self, value, tolerance, what):
        self.check(bool(np.isfinite(value) and abs(value) <= tolerance), f"{what}: {value:.3g} (<= {tolerance:.3g})")

    def finish(self):
        print("all checks passed" if self.failures == 0 else "SOME CHECKS FAILED")
        return 0 if self.failures == 0 else 1


def rotation_log(R):
    """The rotation vector of a rotation matrix (the SO(3) logarithm)."""
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-8:
        return 0.5 * axis
    if np.pi - angle < 1e-6:  # near pi: recover the axis from the symmetric part
        column = np.argmax(np.diag(R))
        vector = (R[:, column] + np.eye(3)[:, column]) / np.sqrt(2.0 * (1.0 + R[column, column]))
        return angle * vector / np.linalg.norm(vector)
    return angle / (2.0 * np.sin(angle)) * axis


def quaternion_from_rpy(roll, pitch, yaw):
    """Unit quaternion (w, x, y, z) of the rotation Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (f(a / 2) for a in (roll, pitch, yaw) for f in (np.cos, np.sin))
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def step_dynamics(model, workspace, q, v, tau, dt, external_forces=None):
    """One semi-implicit Euler step of the forward dynamics: a = ABA(q, v, tau), v += dt a, q += dt v.
    `external_forces` is (num_bodies, 6) [moment, force] in each body's frame, or None. Returns (q, v)."""
    a = arti.aba(model, q, v, tau, external_forces=external_forces, workspace=workspace)
    v = v + dt * a
    return arti.integrate(model, q, v, dt), v


def random_states(model, robots, seed=1):
    """N random valid configurations with random velocities and accelerations, in the batch layout (the batch
    is the LAST axis): q (nq, N), v and a (nv, N)."""
    rng = np.random.default_rng(seed)
    q = np.stack([arti.random_configuration(model, seed=seed * 100003 + i) for i in range(robots)], axis=1)
    return q, rng.uniform(-1, 1, (model.nv, robots)), rng.uniform(-1, 1, (model.nv, robots))


def scalar_reference(model, q, v, a, robot, frame):
    """What the scalar algorithms give for one robot of the batch: (tau, M, J)."""
    qi, vi, ai = q[:, robot], v[:, robot], a[:, robot]
    return arti.rnea(model, qi, vi, ai), arti.crba(model, qi), arti.frame_jacobian(model, qi, frame)


def seconds_per_call(repetitions, work):
    """Average wall time of work() in seconds over `repetitions` runs (after one warm-up run)."""
    work()
    start = time.perf_counter()
    for _ in range(repetitions):
        work()
    return (time.perf_counter() - start) / repetitions
