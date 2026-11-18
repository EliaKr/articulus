# Tutorial 7: many robots on the CPU with SIMD batches. Run from the repository root.
import time
import numpy as np
import articulus as arti
import articulus.batch as batch

model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
nv = model.nv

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

# --8<-- [start:derivatives]
dtau_dq, dtau_dv = batch.rnea_derivatives(ws, Q, V, A)        # (robots, nv, nv) each
tau, q_bar, v_bar, a_bar = batch.rnea_vjp(ws, Q, V, A, tau)   # a cotangent per robot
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
