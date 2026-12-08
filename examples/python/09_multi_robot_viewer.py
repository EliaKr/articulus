"""View two different robots and independent primitives in one browser scene.

The example also runs headlessly: it integrates valid configurations for both copied model instances and checks
that the states remain finite and inside their limits. With ``--viewer``, the robots move independently while the
Panda placement and an obstacle move as separate scene entities.
"""
import sys
import time

import numpy as np

import articulus as arti
from common import Report, load_robot, parse_args


args = parse_args("View two robots and independent scene objects.", robots=("go2", "a1"), seconds=10.0)
moving = load_robot(args.robot, free_floating_base=True)
arm = load_robot("panda", free_floating_base=False)

viewer = None
if args.viewer:
    if arti.viz is None:
        sys.exit("this build of articulus has no viewer (build with ARTICULUS_BUILD_VIEWER=ON)")

    def placement(x, y=0.0):
        pose = np.eye(4)
        pose[0, 3] = x
        pose[1, 3] = y
        return pose

    moving_pose = placement(-1.0)
    moving_pose[2, 3] = 0.85
    arm_pose = placement(1.0)
    # --8<-- [start:scene]
    moving_instance = arti.viz.ModelInstance(
        moving.model, moving.urdf_path, collision=args.collision, name=moving.name, pose=moving_pose)
    arm_instance = arti.viz.ModelInstance(
        arm.model, arm.urdf_path, collision=args.collision, name="panda", pose=arm_pose)
    box_init = placement(0.0, -0.45)
    box_init[2, 3] = 0.15
    box = arti.viz.SceneObject(
        "box", kind="box", size=np.array([0.5, 0.5, 0.3]), pose=box_init,
        color=np.array([0.9, 0.2, 0.05, 1.0]))
    cylinder_pose = placement(0.0, 0.45)
    cylinder_pose[2, 3] = 0.3
    cylinder = arti.viz.SceneObject(
        "cylinder", kind="cylinder", radius=0.16, length=0.6, pose=cylinder_pose,
        color=np.array([0.1, 0.45, 0.95, 1.0]))
    viewer = arti.viz.Viewer([moving_instance, arm_instance], objects=[box, cylinder], port=args.port)
    # --8<-- [end:scene]
    print(f"Viewer: open {viewer.url} in a browser (waiting up to {args.wait:g} s for a tab to connect)")
    deadline = time.monotonic() + args.wait
    while viewer.connected_clients == 0 and time.monotonic() < deadline:
        time.sleep(0.05)
    if viewer.connected_clients > 0:
        print("Viewer: tab connected, waiting for its meshes to load...")
        if not viewer.wait_until_loaded(60.0):
            print("Viewer: the page did not finish loading; continuing")
    viewer_start = time.monotonic()

moving_q = arti.neutral(moving.model)
arm_q = arti.neutral(arm.model)
dt = 1.0 / 60.0
worst_moving_violation = 0.0
worst_arm_violation = 0.0
last_viewer_time = -1.0
for step in range(int(args.seconds / dt) + 1):
    t = step * dt
    idx_m = np.arange(moving.model.nv)
    amp_m = np.where(idx_m < 6, np.where(idx_m == 5, 0.12, 0.20), 0.35)
    phase_m = np.where(idx_m < 6, 0.0, 0.31 * idx_m)
    moving_v = amp_m * np.sin(0.5 * np.pi * t + phase_m)
    arm_v = 0.30 * np.cos(0.8 * t + 0.23 * np.arange(arm.model.nv) + 0.5)
    moving_q = arti.integrate(moving.model, moving_q, moving_v, dt)
    arm_q = arti.integrate(arm.model, arm_q, arm_v, dt)
    moving_clamped = np.clip(moving_q, moving.model.lower_q_limits, moving.model.upper_q_limits)
    arm_clamped = np.clip(arm_q, arm.model.lower_q_limits, arm.model.upper_q_limits)
    worst_moving_violation = max(worst_moving_violation, float(np.abs(moving_q - moving_clamped).max()))
    worst_arm_violation = max(worst_arm_violation, float(np.abs(arm_q - arm_clamped).max()))
    moving_q, arm_q = moving_clamped, arm_clamped

    if viewer is not None and t - last_viewer_time >= 1.0 / 60.0:
        last_viewer_time = t
        arm_pose = placement(1.0, 0.12 * np.sin(0.6 * t))
        box_pose = placement(0.0, -0.45 + 0.1 * np.sin(0.9 * t))
        box_pose[2, 3] = 0.15
        # --8<-- [start:update]
        update = arti.viz.Update()
        update.model_pose(1, arm_pose).model(0, moving_q).model(1, arm_q).object_pose(0, box_pose)
        viewer.apply(update)
        # --8<-- [end:update]
        delay = viewer_start + t - time.monotonic()
        if delay > 0:
            time.sleep(delay)

report = Report()
report.check(bool(arti.is_configuration_valid(moving.model, moving_q, tolerance=1e-9)),
             f"{moving.name} configuration is valid")
report.check(bool(arti.is_configuration_valid(arm.model, arm_q, tolerance=1e-9)),
             "panda configuration is valid")
report.check(bool(np.all(np.isfinite(moving_q)) and np.all(np.isfinite(arm_q))),
             "both states stayed finite")
print(f"largest limit corrections: {moving.name} {worst_moving_violation:.3g}, panda {worst_arm_violation:.3g}")
sys.exit(report.finish())
