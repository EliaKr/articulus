# Tutorial 4: dynamics. Run from the repository root.
# --8<-- [start:setup]
import numpy as np
import articulus as arti

model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
q = arti.random_configuration(model, seed=0)
rng = np.random.default_rng(0)
v = rng.standard_normal(model.nv)
a = rng.standard_normal(model.nv)
# --8<-- [end:setup]

# --8<-- [start:rnea_aba]
tau = arti.rnea(model, q, v, a)      # inverse dynamics: the forces that produce a
a2 = arti.aba(model, q, v, tau)      # forward dynamics: the accelerations that tau produces
print(np.allclose(a2, a))            # True
# --8<-- [end:rnea_aba]

# --8<-- [start:terms]
M = arti.crba(model, q)                      # (nv, nv) mass matrix
h = arti.nonlinear_effects(model, q, v)      # C(q, v) v + g(q) = rnea(q, v, 0)
g = arti.generalized_gravity(model, q)       # g(q) = rnea(q, 0, 0)
print(np.allclose(M @ a + h, tau))           # True: tau = M a + h
Minv = arti.inverse_mass_matrix(model, q)    # straight from the articulated-body recursion
print(np.allclose(Minv @ M, np.eye(model.nv)))
# --8<-- [end:terms]

# --8<-- [start:external]
forces = np.zeros((model.num_bodies, 6))     # one wrench per body, (torque, force), in the body frame
base = model.body_index("base")
forces[base] = [0, 0, 0, 0, 0, 50.0]         # 50 N along the base's z axis
a_pushed = arti.aba(model, q, v, tau, external_forces=forces)

# M a + h = tau + J_base^T F, with the base's Jacobian in its own frame (LOCAL)
J_base = arti.body_jacobian(model, q, base, arti.ReferenceFrame.LOCAL)
print(np.allclose(M @ a_pushed + h, tau + J_base.T @ forces[base]))   # True
# --8<-- [end:external]

# --8<-- [start:simulate]
ws = arti.Workspace(model)             # reuse one workspace in a loop
q, v = arti.neutral(model), np.zeros(model.nv)
tau = np.zeros(model.nv)
dt = 1e-3
for step in range(1000):               # one second of free fall
    a = arti.aba(model, q, v, tau, workspace=ws)
    v = v + dt * a                     # semi-implicit Euler: velocity first,
    q = arti.integrate(model, q, v, dt)  # then the configuration with the new velocity
print("base height after 1 s:", q[6])  # about -4.9 m
# --8<-- [end:simulate]
