import numpy as np
import articulus as arti

# A robot: Unitree Go2 with a floating base (nq = 19, nv = 18)
model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
q = arti.random_configuration(model, seed=0)
v, a = np.zeros(model.nv), np.zeros(model.nv)

# Kinematics: where is the front-left foot, and its Jacobian
foot = model.frame_index("FL_foot")
J = arti.frame_jacobian(model, q, foot, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)   # (6, nv)

# Dynamics: inverse (RNEA) and forward (ABA)
tau = arti.rnea(model, q, v, a)          # the torques that hold the robot still
acc = arti.aba(model, q, v, tau)         # ... give back zero acceleration

# Gradients: dL/dq, dL/dv, dL/dtau of a loss on the accelerations, in one call
a_bar = np.ones(model.nv)                # dL/da
acc, tau_bar, q_bar, v_bar = arti.aba_vjp(model, q, v, tau, a_bar)

# Many robots at once on the CPU (SIMD + threads)
import articulus.batch as batch
ws = batch.BatchWorkspace(model, batch_size=1024, threads=0)
Q = np.stack([arti.random_configuration(model, seed=i) for i in range(1024)])
TAU = batch.rnea(ws, Q, np.zeros((1024, model.nv)), np.zeros((1024, model.nv)))   # (1024, nv)
print(TAU.shape, np.allclose(acc, 0))
