# Tutorial 8: many robots on a GPU with CUDA batches. Run from the repository root.
# --8<-- [start:setup]
import numpy as np
import articulus as arti

model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
nv = model.nv

cu = arti.cuda                                    # None when articulus has no CUDA backend
if cu is None or not cu.is_available():
    raise SystemExit("no CUDA backend or no CUDA device")

robots = 4096
device = cu.DeviceModel(model)                    # a copy of the model on the GPU
batch = cu.Batch(device, model, batch_size=robots)  # device buffers for 4096 robots
# --8<-- [end:setup]

# --8<-- [start:run]
rng = np.random.default_rng(0)
Q = np.stack([arti.random_configuration(model, seed=i) for i in range(robots)])
V = rng.standard_normal((robots, nv))
A = rng.standard_normal((robots, nv))

batch.upload(q=Q, v=V, a=A)     # host -> device, (robots, nq) and (robots, nv)
tau = cu.rnea(batch)            # runs on the GPU, returns (robots, nv) on the host
batch.upload(tau=tau)
acc = cu.aba(batch)
print(np.allclose(acc, A))      # True
# --8<-- [end:run]

# --8<-- [start:resident]
# Transfers cost more than most kernels: chain calls on the device and download only the result.
batch.upload(q=Q, v=V, a=A)
cu.rnea(batch, download=False)                  # tau stays on the device...
cu.aba(batch, download=False)                   # ...and is aba's input
acc = batch.download_accelerations()
print(np.allclose(acc, A))                      # True
# --8<-- [end:resident]

# --8<-- [start:vjp]
batch.upload(q=Q, v=V, a=A)
batch.upload_cotangents(tau_bar=np.ones((robots, nv)))
tau, q_bar, v_bar, a_bar = cu.rnea_vjp(batch)   # one cotangent per robot
print(q_bar.shape)                              # (4096, 18)

# robot 3's row is what the single-robot CPU function returns
_, q_bar3, v_bar3, a_bar3 = arti.rnea_vjp(model, Q[3], V[3], A[3], np.ones(nv))
print(np.allclose(q_bar[3], q_bar3))            # True
# --8<-- [end:vjp]
assert np.allclose(v_bar[3], v_bar3) and np.allclose(a_bar[3], a_bar3)

# --8<-- [start:tensors]
# CUDA tensors in, CUDA tensors out: nothing goes through the host (requires PyTorch with CUDA).
try:
    import torch
except ImportError:
    raise SystemExit(0)

f64 = dict(dtype=torch.float64, device="cuda")
q, v, a = torch.tensor(Q, **f64), torch.tensor(V, **f64), torch.tensor(A, **f64)

batch.upload_cuda(q=q, v=v, a=a)                # device -> device copy into the batch
tau = cu.rnea_cuda(batch)                       # a new (robots, nv) CUDA tensor
print(tau.shape, tau.device)                    # torch.Size([4096, 18]) cuda:0
# --8<-- [end:tensors]

# --8<-- [start:per_call]
# No copy at all: given the DeviceModel, a call reads its input tensors where they are and
# writes into out=.
acc = torch.empty(robots, nv, **f64)
cu.aba_cuda(device, q, v, tau, out=acc)         # reads q, v, tau in place, writes acc
print(torch.allclose(acc, a))                   # True
# --8<-- [end:per_call]

# --8<-- [start:bind]
# Or bind tensors to a batch: it then uses them as its own arrays, inputs and outputs.
batch.bind(q=q, v=v, tau=tau, a=acc)
for step in range(3):
    tau.mul_(1.01)                              # new values, written in place
    cu.aba_cuda(batch)                          # reads q, v, tau; writes acc and returns it
print(torch.allclose(acc, cu.aba_cuda(device, q, v, tau)))   # True
batch.unbind()                                  # back to the batch's own arrays
# --8<-- [end:bind]
