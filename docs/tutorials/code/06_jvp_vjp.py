# Tutorial 6: JVPs and VJPs, derivatives without the matrices. Run from the repository root.
# --8<-- [start:setup]
import numpy as np
import articulus as arti

model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
nv = model.nv
q = arti.random_configuration(model, seed=0)
rng = np.random.default_rng(0)
v = rng.standard_normal(nv)
a = rng.standard_normal(nv)
dtau_dq, dtau_dv = arti.rnea_derivatives(model, q, v, a)
M = arti.crba(model, q)
# --8<-- [end:setup]

# --8<-- [start:jvp]
dq, dv, da = rng.standard_normal(nv), rng.standard_normal(nv), rng.standard_normal(nv)
tau, dtau = arti.rnea_jvp(model, q, v, a, dq, dv, da)    # the change of tau along (dq, dv, da)
print(np.allclose(dtau, dtau_dq @ dq + dtau_dv @ dv + M @ da))   # True, without any matrix
# --8<-- [end:jvp]

# --8<-- [start:vjp]
tau_bar = rng.standard_normal(nv)                         # a cotangent on tau (dL/dtau)
tau, q_bar, v_bar, a_bar = arti.rnea_vjp(model, q, v, a, tau_bar)
print(np.allclose(q_bar, dtau_dq.T @ tau_bar))            # True: dL/dq
print(np.allclose(v_bar, dtau_dv.T @ tau_bar))            # True: dL/dv
print(np.allclose(a_bar, M @ tau_bar))                    # True: dL/da (M is symmetric)
# --8<-- [end:vjp]

# --8<-- [start:adjoint]
# The JVP and the VJP are each other's transpose: tau_bar . dtau = q_bar . dq + v_bar . dv + a_bar . da
print(np.isclose(tau_bar @ dtau, q_bar @ dq + v_bar @ dv + a_bar @ da))   # True
# --8<-- [end:adjoint]

# --8<-- [start:gradient]
# The gradient of a loss on the accelerations, L = 1/2 |aba(q, v, tau) - a_target|^2,
# with respect to every input at once: seed aba_vjp with a_bar = dL/da = a - a_target.
a_target = rng.standard_normal(nv)
tau = rng.standard_normal(nv)
acceleration = arti.aba(model, q, v, tau)
_, dL_dtau, dL_dq, dL_dv = arti.aba_vjp(model, q, v, tau, acceleration - a_target)

def loss(q, v, tau):
    return 0.5 * np.sum((arti.aba(model, q, v, tau) - a_target) ** 2)

# A finite difference along (eq, ev, etau) against the gradient's dot product with it
eps = 1e-6
eq, ev, etau = rng.standard_normal(nv), rng.standard_normal(nv), rng.standard_normal(nv)
fd = (loss(arti.integrate(model, q, eq, eps), v + eps * ev, tau + eps * etau) - loss(q, v, tau)) / eps
print(np.isclose(fd, dL_dq @ eq + dL_dv @ ev + dL_dtau @ etau, rtol=1e-4))   # True
# --8<-- [end:gradient]
