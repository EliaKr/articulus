# Tutorial 3: kinematics, frames and Jacobians. Run from the repository root.
# --8<-- [start:setup]
import numpy as np
import articulus as arti

model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
q = arti.random_configuration(model, seed=0)
rng = np.random.default_rng(0)
v = rng.standard_normal(model.nv)
a = rng.standard_normal(model.nv)
# --8<-- [end:setup]

# --8<-- [start:poses]
body_poses, frame_poses = arti.forward_frame_kinematics(model, q)   # (14, 4, 4) and (60, 4, 4)
foot = model.frame_index("FL_foot")
pose = frame_poses[foot]                                             # 4x4: [R p; 0 1]
print("FL_foot is at", pose[:3, 3])                                  # world position of the frame
print("its z axis points along", pose[:3, 2])                        # its axes are R's columns
# --8<-- [end:poses]

# --8<-- [start:frame_kinematics]
feet = [model.frame_index(name) for name in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")]
pose, velocity, _ = arti.frame_kinematics(model, q, feet, v, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
print(pose.shape, velocity.shape)    # (4, 12): rotation row-major then translation; (4, 6): angular, linear
print("FL_foot angular velocity", velocity[0, :3])   # rad/s, world axes
print("FL_foot linear velocity", velocity[0, 3:])    # m/s of the foot's origin
# --8<-- [end:frame_kinematics]

# --8<-- [start:accelerations]
body_acc = arti.forward_accelerations(model, q, v, a, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
_, _, acceleration = arti.frame_kinematics(model, q, feet, v, a, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
print("base spatial acceleration", body_acc[1])          # (angular, linear), excludes gravity
print("FL_foot angular acceleration", acceleration[0, :3])
print("FL_foot linear acceleration", acceleration[0, 3:])
# --8<-- [end:accelerations]

# --8<-- [start:jacobian]
J = arti.frame_jacobian(model, q, foot, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)   # (6, nv)
print(np.allclose(J @ v, velocity[0]))   # True: the Jacobian maps v to the frame's velocity
# --8<-- [end:jacobian]

# --8<-- [start:com]
com, vcom = arti.center_of_mass(model, q, v)        # world frame
Jcom = arti.center_of_mass_jacobian(model, q)       # (3, nv)
print(np.allclose(Jcom @ v, vcom))                  # True
# --8<-- [end:com]

# --8<-- [start:workspace]
ws = arti.Workspace(model)
arti.forward_kinematics(model, q, workspace=ws)     # poses of every body, kept in ws
arti.compute_jacobians(model, workspace=ws)         # every joint's column, kept in ws
J_feet = [arti.frame_jacobian(model, f, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, workspace=ws) for f in feet]
print(np.allclose(J_feet[0], J))                    # True, at a fraction of the cost per foot
# --8<-- [end:workspace]
