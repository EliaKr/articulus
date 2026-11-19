# Tutorial 9: differentiable dynamics in PyTorch. Run from the repository root.
import numpy as np
import torch
import articulus as arti
import articulus.torch as at

# --8<-- [start:aba]
model = arti.load_urdf("assets/urdf/panda/panda.urdf", constrain_mimic_joints=True)  # fixed base, nq == nv
robots, nv = 64, model.nv

q = torch.tensor(np.stack([arti.random_configuration(model, seed=i) for i in range(robots)]), requires_grad=True)
v = torch.zeros(robots, nv, dtype=torch.float64)
tau = torch.zeros(robots, nv, dtype=torch.float64, requires_grad=True)

a = at.aba(model, q, v, tau)      # (robots, nv), an ordinary differentiable tensor
a.square().sum().backward()       # gradients from the analytical VJPs
print(q.grad.shape, tau.grad.shape)
# --8<-- [end:aba]

# --8<-- [start:rollout]
# Learn the constant torques that bring every arm to its target in 0.5 s, by backpropagating
# through 50 steps of semi-implicit Euler.
q0 = q.detach()                       # each arm starts somewhere else
target = q0 + 0.2                     # and moves every joint by 0.2
tau = torch.zeros(robots, nv, dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.Adam([tau], lr=2.0)
dt = 0.01
for iteration in range(200):
    q, v = q0, torch.zeros(robots, nv, dtype=torch.float64)
    for step in range(50):
        v = v + dt * at.aba(model, q, v, tau)
        q = q + dt * v                 # revolute and prismatic joints: integrate is a plain sum
    loss = ((q - target) ** 2).sum(dim=1).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(f"loss after training: {loss.item():.2e}")
# --8<-- [end:rollout]

# --8<-- [start:cuda]
if torch.cuda.is_available() and arti.cuda is not None:
    q_gpu = q0.cuda().requires_grad_()
    tau_gpu = torch.zeros(robots, nv, dtype=torch.float64, device="cuda", requires_grad=True)
    a = at.aba(model, q_gpu, torch.zeros_like(tau_gpu), tau_gpu)   # the same call, on the GPU
    a.sum().backward()
    print(a.device, tau_gpu.grad.device)                           # cuda:0 cuda:0
# --8<-- [end:cuda]

# --8<-- [start:cuda_copies]
if torch.cuda.is_available() and arti.cuda is not None:
    gpu = dict(dtype=torch.float64, device="cuda")     # the model's dtype: Model -> float64
    q = q0.to(**gpu)                                   # the one host -> device copy, before the loop
    v = torch.zeros(robots, nv, **gpu)                 # created on the device: no copy
    tau = torch.zeros(robots, nv, **gpu)
    a = torch.empty(robots, nv, **gpu)
    with torch.no_grad():                              # out= is for loops that are not differentiated
        for step in range(50):
            at.aba(model, q, v, tau, out=a)            # reads q, v, tau in place, writes into a
            v += dt * a
            q += dt * v
    print(q.device, float(q.abs().max()))              # .cpu() and float() copy to the host: once, at the end
# --8<-- [end:cuda_copies]
