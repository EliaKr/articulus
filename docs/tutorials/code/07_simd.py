# Tutorial 7: many robots on the CPU with SIMD batches. Run from the repository root.
# --8<-- [start:setup]
import time
import numpy as np
import articulus as arti
import articulus.batch as batch

model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
nv = model.nv
# --8<-- [end:setup]

# --8<-- [start:workspace]
robots = 1024
ws = batch.BatchWorkspace(model, batch_size=robots, threads=0)   # threads=0: one per physical core
# --8<-- [end:workspace]

# --8<-- [start:state]
rng = np.random.default_rng(0)
Q = np.stack([arti.random_configuration(model, seed=i) for i in range(robots)])   # (robots, nq)
V = rng.standard_normal((robots, nv))                                             # (robots, nv)
A = rng.standard_normal((robots, nv))
# --8<-- [end:state]

# --8<-- [start:algorithms]
tau = batch.rnea(ws, Q, V, A)                 # (robots, nv)
acc = batch.aba(ws, Q, V, tau)                # (robots, nv)
M = batch.crba(ws, Q)                         # (robots, nv, nv)
foot = model.frame_index("FL_foot")
J = batch.frame_jacobian(ws, Q, foot)         # (robots, 6, nv)
print(np.allclose(acc, A))                    # True
print(np.allclose(tau[7], arti.rnea(model, Q[7], V[7], A[7])))   # row i is robot i
# --8<-- [end:algorithms]

# --8<-- [start:copies]
# Inputs are read in place when they are C-contiguous and of the model's dtype (float64 here).
tau = batch.rnea(ws, Q, V, A)                 # no copy of Q, V or A
Q_f32 = Q.astype(np.float32)
tau = batch.rnea(ws, Q_f32, V, A)             # converted to float64 first: one copy of Q
Q_t = np.asfortranarray(Q)
tau = batch.rnea(ws, Q_t, V, A)               # not C-contiguous: one copy too
print(Q.flags["C_CONTIGUOUS"], Q_t.flags["C_CONTIGUOUS"])   # True False
# Every call returns a new output array.
# --8<-- [end:copies]

# --8<-- [start:derivatives]
dtau_dq, dtau_dv = batch.rnea_derivatives(ws, Q, V, A)        # (robots, nv, nv) each
tau_bar = np.ones((robots, nv))
tau, q_bar, v_bar, a_bar = batch.rnea_vjp(ws, Q, V, A, tau_bar)   # one cotangent per robot
_, q_bar7, _, _ = arti.rnea_vjp(model, Q[7], V[7], A[7], tau_bar[7])
print(np.allclose(q_bar[7], q_bar7))                          # True: row i is robot i
# --8<-- [end:derivatives]

# --8<-- [start:timing]
start = time.perf_counter()
for _ in range(100):
    batch.aba(ws, Q, V, tau)
batched = (time.perf_counter() - start) / 100
start = time.perf_counter()
for i in range(robots):
    arti.aba(model, Q[i], V[i], tau[i])
looped = time.perf_counter() - start
print(f"aba: {1e6 * batched / robots:.3f} us per robot batched, {1e6 * looped / robots:.3f} us in a Python loop")
# --8<-- [end:timing]
