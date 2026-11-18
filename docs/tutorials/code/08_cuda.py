# Tutorial 8: many robots on a GPU with CUDA batches. Run from the repository root.
import numpy as np
import articulus as arti

model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
nv = model.nv

# --8<-- [start:setup]
cu = arti.cuda                                    # None when articulus has no CUDA backend
if cu is None or not cu.is_available():
    raise SystemExit("no CUDA backend or no CUDA device")

robots = 4096
device = cu.DeviceModel(model)                    # a copy of the model on the GPU
gpu = cu.Batch(device, model, batch_size=robots)  # device buffers for 4096 robots
# --8<-- [end:setup]

rng = np.random.default_rng(0)
Q = np.stack([arti.random_configuration(model, seed=i) for i in range(robots)])
V = rng.standard_normal((robots, nv))
A = rng.standard_normal((robots, nv))

# --8<-- [start:run]
gpu.upload(q=Q, v=V, a=A)       # host -> device, (robots, nq) and (robots, nv)
tau = cu.rnea(gpu)              # runs on the GPU, returns (robots, nv) on the host
gpu.upload(tau=tau)
acc = cu.aba(gpu)
print(np.allclose(acc, A))      # True
# --8<-- [end:run]

# --8<-- [start:resident]
# Transfers cost more than most kernels: chain calls on the device and download only the result.
gpu.upload(q=Q, v=V, a=A)
cu.rnea(gpu, download=False)                    # tau stays on the device...
cu.aba(gpu, download=False)                     # ...and is aba's input
acc = gpu.download_accelerations()
print(np.allclose(acc, A))                      # True
# --8<-- [end:resident]

# --8<-- [start:vjp]
gpu.upload(q=Q, v=V, a=A)
gpu.upload_cotangents(tau_bar=np.ones((robots, nv)))
tau, q_bar, v_bar, a_bar = cu.rnea_vjp(gpu)     # one cotangent per robot
print(q_bar.shape)                              # (4096, 18)
# --8<-- [end:vjp]

# (not shown) the GPU agrees with the scalar CPU functions
_, q_bar0, v_bar0, a_bar0 = arti.rnea_vjp(model, Q[3], V[3], A[3], np.ones(nv))
assert np.allclose(q_bar[3], q_bar0) and np.allclose(v_bar[3], v_bar0) and np.allclose(a_bar[3], a_bar0)
