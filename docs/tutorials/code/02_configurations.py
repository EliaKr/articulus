# Tutorial 2: configurations and velocities. Run from the repository root.
# --8<-- [start:setup]
import numpy as np
import articulus as arti

model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
# --8<-- [end:setup]

# --8<-- [start:neutral]
q = arti.neutral(model)          # (nq,) = (19,)
print(q[:7])                     # base: quaternion (w, x, y, z) = (1, 0, 0, 0), then position (0, 0, 0)
print(q[7:])                     # the 12 leg joints, at the middle of their limits
# --8<-- [end:neutral]

# --8<-- [start:random]
q = arti.random_configuration(model, seed=0)   # within the joint limits, a unit quaternion
print(arti.is_configuration_valid(model, q))   # True
print(np.linalg.norm(q[:4]))                   # 1.0
# --8<-- [end:random]

# --8<-- [start:integrate]
v = np.zeros(model.nv)           # (nv,) = (18,)
v[0:3] = [0.0, 0.0, 1.0]         # base angular velocity, in the base frame: 1 rad/s about z
v[3:6] = [0.5, 0.0, 0.0]         # base linear velocity, in the base frame: 0.5 m/s forward
v[6] = 2.0                       # FL hip joint, 2 rad/s

dt = 0.01
q_next = arti.integrate(model, q, v, dt)       # q (+) v dt, on every joint's own manifold
print(arti.is_configuration_valid(model, q_next))  # True: the quaternion stays a unit quaternion
# --8<-- [end:integrate]

# --8<-- [start:difference]
v_back = arti.difference(model, q, q_next) / dt    # the velocity that takes q to q_next in dt
print(np.allclose(v_back, v))                      # True
print(arti.distance(model, q, q_next))             # the norm of difference(q, q_next)
q_half = arti.interpolate(model, q, q_next, 0.5)   # halfway along the same path
print(arti.is_configuration_valid(model, q_half))  # True
# --8<-- [end:difference]
