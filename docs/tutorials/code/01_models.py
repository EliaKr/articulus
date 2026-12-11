# Tutorial 1: models, URDF, and MJCF loading. Run from the repository root.
# --8<-- [start:load]
import numpy as np
import articulus as arti

# 1. Load a quadruped from URDF: Go2's URDF has no floating joint, so ask for an SE(3) base.
model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
print(model)  # <articulus.Model bodies=14 nq=19 nv=18 frames=60>
# --8<-- [end:load]

# --8<-- [start:load_mjcf]
# 2. Load a 6-DoF arm from MuJoCo XML (MJCF): UR5e is fixed-base and defines <site> frames
#    and <actuator> effort limits directly in the XML.
arm = arti.load_mjcf("assets/mjcf/ur5e/ur5e.xml")
print(arm)  # <articulus.Model bodies=7 nq=6 nv=6 frames=2>
print("UR5e mass:", arti.total_mass(arm), "kg")
print("UR5e frames:", arm.frame_names)
print("UR5e effort limits:", arm.effort_limits)
# --8<-- [end:load_mjcf]

# --8<-- [start:inspect]
print("configuration size nq =", model.nq)   # 7 (base: quaternion + position) + 12 joints
print("velocity size nv =", model.nv)        # 6 (base twist) + 12 joints
print("mass:", arti.total_mass(model), "kg")
print("gravity:", model.gravity)

for body, name in enumerate(model.body_names):
    print(f"body {body:2d} {name:10s} joint {model.joint_kinds[body]:8s} q[{model.q_index[body]}] v[{model.v_index[body]}]")
# --8<-- [end:inspect]

# --8<-- [start:frames]
# Fixed links are merged into their parents and kept as frames, together with one frame per
# visual and collision geometry ("FL_calf::collision[0]").
links = [name for name in model.frame_names if "::" not in name]
print("frames:", links)
foot = model.frame_index("FL_foot")
ee = arm.frame_index("attachment_site")
# --8<-- [end:frames]

# --8<-- [start:build]
pendulum = arti.Model()
pendulum.add_root()                                                   # body 0, the fixed world
link = arti.Inertia(1.0, np.array([0.0, 0.0, -0.5]), 0.01 * np.eye(3))  # mass, center of mass, inertia at it
upper = pendulum.add_body("upper", 0, arti.Joint.revolute(np.array([0.0, 1.0, 0.0])), np.eye(4), link)
below = np.eye(4)
below[2, 3] = -1.0                                                    # the second joint hangs 1 m lower
lower = pendulum.add_body("lower", upper, arti.Joint.revolute(np.array([0.0, 1.0, 0.0])), below, link)
pendulum.add_frame("tip", lower, below)
print(pendulum)  # <articulus.Model bodies=3 nq=2 nv=2 frames=1>
# --8<-- [end:build]
