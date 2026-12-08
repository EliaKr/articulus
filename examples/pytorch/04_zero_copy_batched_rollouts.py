"""Zero-copy dynamics in PyTorch: what `articulus.torch` copies, and how to make it copy nothing.

`at.aba` reads its input tensors where they are when they are contiguous and of the model's dtype; anything else
(a column slice of a larger tensor, a transpose, another dtype on the CPU) is copied first. Every call returns a
new tensor, unless it is given `out=` (outside autograd), in which case it writes into yours. The example checks
both claims: the results are the same whichever way, and with contiguous inputs and `out=` a CUDA loop allocates
no memory at all (PyTorch's allocator counts every byte)."""
import sys
import time

import numpy as np

import articulus as arti
from common import Report, load_robot, parse_args

args = parse_args("Zero-copy dynamics in PyTorch.", robots=("panda",),
                  options=[("robots", int, 4096, "number of robots in the batch"),
                           ("steps", int, 50, "steps per run"),
                           ("repetitions", int, 5, "timing repetitions")])
try:
    import torch
    import articulus.torch as at
except ImportError:
    print("PyTorch is not installed: skipping")
    sys.exit(0)

model = load_robot(args.robot, False).model       # a fixed base: q is a plain (batch, nq) tensor
N, nv = args.robots, model.nv
dt, kd = 1e-3, 2.0
q_start = np.stack([arti.random_configuration(model, seed=i) for i in range(N)])
report = Report()


# --8<-- [start:zero_copy]
def run_steps(state, device, contiguous=True, out=False):
    """`args.steps` semi-implicit Euler steps of a damped arm, outside autograd. `state` is one (N, 2 nv)
    tensor holding q and v side by side, the way a simulator might keep them."""
    if contiguous:
        q, v = state[:, :nv].contiguous(), state[:, nv:].contiguous()   # separate tensors, made once
    else:
        q, v = state[:, :nv], state[:, nv:]                              # column slices: strided views
    a = torch.empty(N, nv, dtype=state.dtype, device=device) if out else None
    with torch.no_grad():
        for _ in range(args.steps):
            tau = -kd * v
            if out:
                at.aba(model, q, v, tau, out=a)        # written into a: no new tensor
            else:
                a = at.aba(model, q, v, tau)           # a new tensor every step
            v += dt * a                                # in place, into q's and v's own memory
            q += dt * v                                # revolute and prismatic joints: integrate is a sum
    return torch.cat([q, v], dim=1)
# --8<-- [end:zero_copy]


def seconds(work, device):
    work()
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.repetitions):
        work()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / (args.repetitions * args.steps)


rng = np.random.default_rng(7)
v_start = rng.uniform(-0.5, 0.5, size=(N, nv))
state = torch.cat([torch.tensor(q_start), torch.tensor(v_start, dtype=torch.float64)], dim=1)

# ---- On the CPU ------------------------------------------------------------------------------------------------
print(f"{args.robot}: {N} robots, {args.steps} steps per run")
reference = run_steps(state.clone(), "cpu", contiguous=True, out=True)
slices = run_steps(state.clone(), "cpu", contiguous=False)
report.small((slices - reference).abs().max().item(), 1e-12, "CPU: slices (copied) and contiguous tensors agree")

q, v = state[:, :nv].contiguous(), state[:, nv:].contiguous()
a = torch.empty(N, nv, dtype=torch.float64)
with torch.no_grad():
    returned = at.aba(model, q, v, -kd * v, out=a)
report.check(returned.data_ptr() == a.data_ptr(), "CPU: out= returns your tensor")

single = at.aba(model, q.float(), v.float(), (-kd * v).float())     # float32 tensors, float64 model
report.small((single.double() - returned).abs().max().item(), 1e-4,
             "CPU: float32 tensors are converted, and computed in the model's precision")
cpu_times = [(name, seconds(lambda: run_steps(state.clone(), "cpu", contiguous, out), "cpu"))
             for name, contiguous, out in (("slices, copied", False, False), ("contiguous", True, False),
                                           ("contiguous, out=", True, True))]

# ---- On CUDA ---------------------------------------------------------------------------------------------------
cuda_times = []
if torch.cuda.is_available() and arti.cuda is not None:
    gpu_state = state.cuda()
    gpu_reference = run_steps(gpu_state.clone(), "cuda", contiguous=True, out=True)
    report.small((gpu_reference.cpu() - reference).abs().max().item(), 1e-10, "CUDA and the CPU agree")
    gpu_slices = run_steps(gpu_state.clone(), "cuda", contiguous=False)
    report.small((gpu_slices - gpu_reference).abs().max().item(), 1e-12, "CUDA: slices and contiguous tensors agree")

    # Count the bytes the dynamics call itself allocates: PyTorch's allocator sees every tensor.
    q, v = gpu_state[:, :nv].contiguous(), gpu_state[:, nv:].contiguous()
    tau, a = -kd * v, torch.empty(N, nv, dtype=torch.float64, device="cuda")

    def peak_bytes(call):
        call()                                   # warm up: the cached batch is created on the first call
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        call()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    with torch.no_grad():
        zero = peak_bytes(lambda: at.aba(model, q, v, tau, out=a))
        fresh = peak_bytes(lambda: at.aba(model, q, v, tau))
        sliced = peak_bytes(lambda: at.aba(model, gpu_state[:, :nv], gpu_state[:, nv:], tau, out=a))
    report.check(zero == 0, f"CUDA: contiguous inputs and out= allocate nothing ({zero} bytes)")
    report.check(fresh >= a.numel() * 8, f"CUDA: without out=, the result is a new tensor ({fresh} bytes)")
    report.check(sliced >= 2 * a.numel() * 8, f"CUDA: slices are copied before the call ({sliced} bytes)")
    cuda_times = [(name, seconds(lambda: run_steps(gpu_state.clone(), "cuda", contiguous, out), "cuda"))
                  for name, contiguous, out in (("slices, copied", False, False), ("contiguous", True, False),
                                                ("contiguous, out=", True, True))]
else:
    print("no CUDA build or device available: the CUDA part is skipped")

# ---- speed: microseconds per step for the whole batch -------------------------------------------------------------
for device, times in (("CPU", cpu_times), ("CUDA", cuda_times)):
    if times:
        print(f"{device}, per step, {N} robots:")
        for name, step in times:
            print(f"  {name:18s} {1e6 * step:9.1f} us")
sys.exit(report.finish())
