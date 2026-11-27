# Tutorial 5: analytical derivatives as dense matrices. Run from the repository root.
# --8<-- [start:setup]
import numpy as np
import articulus as arti

model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
nv = model.nv
q = arti.random_configuration(model, seed=0)
rng = np.random.default_rng(0)
v = rng.standard_normal(nv)
a = rng.standard_normal(nv)
# --8<-- [end:setup]

# --8<-- [start:rnea]
dtau_dq, dtau_dv = arti.rnea_derivatives(model, q, v, a)   # (nv, nv) each; dtau/da is crba(q)
# --8<-- [end:rnea]

# --8<-- [start:check]
# A derivative in q is along a tangent direction dq (nv entries), not along q's own entries:
# perturb with integrate, never with q + eps * dq.
eps = 1e-6
dq = rng.standard_normal(nv)
tau = arti.rnea(model, q, v, a)
tau_moved = arti.rnea(model, arti.integrate(model, q, dq, eps), v, a)
print(np.allclose((tau_moved - tau) / eps, dtau_dq @ dq, atol=1e-4))   # True
# --8<-- [end:check]

# --8<-- [start:aba]
tau = arti.rnea(model, q, v, a)
da_dq, da_dv, da_dtau, acceleration = arti.aba_derivatives(model, q, v, tau)
print(np.allclose(da_dtau, arti.inverse_mass_matrix(model, q)))   # True: da/dtau is M^-1
# --8<-- [end:aba]

# --8<-- [start:external]
# External forces enter linearly: dtau/dF_B = -J_B^T and da/dF_B = M^-1 J_B^T (J_B in LOCAL).
base = model.body_index("base")
J_base = arti.body_jacobian(model, q, base, arti.ReferenceFrame.LOCAL)   # (6, nv)
da_dF = da_dtau @ J_base.T                                             # (nv, 6)

# The JVP takes a tangent of the external forces: the change of a along dF, with no matrix
forces = np.zeros((model.num_bodies, 6))
force_tangents = np.zeros((model.num_bodies, 6))
force_tangents[base] = rng.standard_normal(6)                          # (torque, force)
zero = np.zeros(nv)
_, da = arti.aba_jvp(model, q, v, tau, zero, zero, zero,
                     external_forces=forces, external_force_tangents=force_tangents)
print(np.allclose(da, da_dF @ force_tangents[base]))                   # True
# --8<-- [end:external]

# --8<-- [start:linearize]
# Linearize one semi-implicit Euler step x+ = f(x, u), with x = (q, v) and u = tau:
#   v+ = v + dt a(q, v, tau),   q+ = integrate(q, v+, dt)
dt = 0.01
v_next = v + dt * acceleration
Dq, Dv = arti.integrate_derivatives(model, q, v_next, dt)   # d q+/d q and d q+/d v+ (tangent layout)
Fq, Fv, Fu = dt * da_dq, np.eye(nv) + dt * da_dv, dt * da_dtau   # d v+/d (q, v, tau)
A = np.block([[Dq + Dv @ Fq, Dv @ Fv], [Fq, Fv]])           # d(q+, v+)/d(q, v), (36, 36)
B = np.vstack([Dv @ Fu, Fu])                                 # d(q+, v+)/d tau, (36, 18)
# --8<-- [end:linearize]

# (not shown) check A and B against a finite difference along a random direction
def step(q, v, tau):
    v_next = v + dt * arti.aba(model, q, v, tau)
    return arti.integrate(model, q, v_next, dt), v_next

dx, du = rng.standard_normal(2 * nv), rng.standard_normal(nv)
q0, v0 = step(q, v, tau)
q1, v1 = step(arti.integrate(model, q, eps * dx[:nv], 1.0), v + eps * dx[nv:], tau + eps * du)
fd = np.concatenate([arti.difference(model, q0, q1), v1 - v0]) / eps
print(np.allclose(fd, A @ dx + B @ du, atol=1e-4))   # True
