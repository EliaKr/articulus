# Tutorial 13: compiling Articulus code with torch.compile. Run from the repository root.
# --8<-- [start:setup]
import time

import numpy as np
import torch
import articulus as arti
import articulus.torch as at

model = arti.load_urdf("assets/urdf/panda/panda.urdf", constrain_mimic_joints=True)   # fixed base: q is a tensor
nv = model.nv
dt = 0.01


def start(robots):
    q0 = torch.tensor(np.stack([arti.random_configuration(model, seed=i) for i in range(robots)]))
    return q0, q0 + 0.2                        # the start, and a target 0.2 rad away in every joint
# --8<-- [end:setup]


# --8<-- [start:function]
def rollout_loss(tau, q0, target):
    """Hold constant torques for 50 steps and measure how far each arm ends from its target."""
    q, v = q0, torch.zeros_like(q0)
    for _ in range(50):
        v = v + dt * at.aba(model, q, v, tau)  # an ordinary Articulus op...
        q = q + dt * v                         # ...mixed with ordinary PyTorch code
    return ((q - target) ** 2).sum(dim=1).mean()


compiled_loss = torch.compile(rollout_loss, fullgraph=True)   # fullgraph: fail rather than break the graph
# --8<-- [end:function]

# --8<-- [start:same]
q0, target = start(64)
tau = torch.zeros(64, nv, dtype=torch.float64, requires_grad=True)

eager = rollout_loss(tau, q0, target)
(grad_eager,) = torch.autograd.grad(eager, tau)

begin = time.perf_counter()
compiled = compiled_loss(tau, q0, target)      # the first call compiles, forward and backward
(grad_compiled,) = torch.autograd.grad(compiled, tau)
print(f"first call, with compilation: {time.perf_counter() - begin:.1f} s")
print(torch.allclose(eager, compiled), torch.allclose(grad_eager, grad_compiled))   # True True
# --8<-- [end:same]

# --8<-- [start:explain]
explanation = torch._dynamo.explain(rollout_loss)(tau, q0, target)
print(explanation.graph_count, explanation.graph_break_count)   # 1 0: one graph, no break
# --8<-- [end:explain]

# --8<-- [start:train]
tau = torch.zeros(64, nv, dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.Adam([tau], lr=2.0)
for iteration in range(200):
    loss = compiled_loss(tau, q0, target)      # no recompilation: same shapes, same model
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(f"loss after training: {loss.item():.2e}")
# --8<-- [end:train]

# --8<-- [start:timing]
def per_call(function, *arguments):
    function(*arguments).backward()            # warm up (and compile)
    begin = time.perf_counter()
    for _ in range(20):
        function(*arguments).backward()
    return (time.perf_counter() - begin) / 20


print(f"eager {1e3 * per_call(rollout_loss, tau, q0, target):.2f} ms, "
      f"compiled {1e3 * per_call(compiled_loss, tau, q0, target):.2f} ms per forward and backward")
# --8<-- [end:timing]

# --8<-- [start:shapes]
q0_small, target_small = start(8)
tau_small = torch.zeros(8, nv, dtype=torch.float64, requires_grad=True)
compiled_loss(tau_small, q0_small, target_small)   # a second batch size: compiled once more, now dynamic
q0_other, target_other = start(16)
tau_other = torch.zeros(16, nv, dtype=torch.float64, requires_grad=True)
begin = time.perf_counter()
compiled_loss(tau_other, q0_other, target_other)   # any further batch size reuses it
print(f"a third batch size: {1e3 * (time.perf_counter() - begin):.1f} ms, no compilation")
# --8<-- [end:shapes]

# --8<-- [start:cuda]
if torch.cuda.is_available() and arti.cuda is not None:
    try:
        import triton  # noqa: F401  Inductor needs Triton for CUDA code
        backend = "inductor"
    except ImportError:
        backend = "aot_eager"                  # compiles the same graph, without generating kernels
    cuda_loss = torch.compile(rollout_loss, fullgraph=True, backend=backend)
    tau_gpu = torch.zeros(64, nv, dtype=torch.float64, device="cuda", requires_grad=True)
    loss = cuda_loss(tau_gpu, q0.cuda(), target.cuda())
    loss.backward()
    print(backend, loss.device, tau_gpu.grad.device)   # cuda:0 cuda:0
# --8<-- [end:cuda]
