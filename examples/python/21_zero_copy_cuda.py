"""A control loop on many robots at once, on the GPU, four ways: with the state copied between host and device at
every step, copied between device buffers, and with no copy at all. Every step, the controller computes the
torques (a damping controller, tau = -kd v), and `cu.step_cuda` computes ABA and one semi-implicit Euler step.

The CUDA tensors are PyTorch's (`articulus.cuda` takes any contiguous CUDA tensor of the model's dtype): the
`*_cuda` functions take and return them. `upload_cuda` copies tensors into the batch's own arrays (device to
device); `bind` makes the batch use your tensors as its arrays, and `out=` makes a call write into yours. The four
ways give the same trajectories; they differ in what is copied, and where."""
import sys

import numpy as np

import articulus as arti
from common import Report, load_robot, parse_args, random_states

args = parse_args("Zero-copy CUDA batches.", robots=("go2", "a1", "g1", "talos", "panda"),
                  options=[("robots", int, 4096, "number of robots in the batch"),
                           ("steps", int, 50, "steps per run"),
                           ("repetitions", int, 5, "timing repetitions")])
cu = arti.cuda
if cu is None or not cu.is_available():
    print("no CUDA build or device available: skipping")
    sys.exit(0)
try:
    import torch
except ImportError:
    print("PyTorch is not installed: skipping (the CUDA tensors of this example are PyTorch's)")
    sys.exit(0)
if not torch.cuda.is_available():
    print("no CUDA build or device available for PyTorch: skipping")
    sys.exit(0)

model = load_robot(args.robot, args.robot != "panda").model
N, nv = args.robots, model.nv
dt, kd = 1e-3, 2.0
q_start, v_start, _ = random_states(model, N)
device = cu.DeviceModel(model)
cuda_batch = cu.Batch(device, model, N)
f64 = dict(dtype=torch.float64, device="cuda")
print(f"{args.robot}: {N} robots, {args.steps} steps per run, on the GPU")


# ---- 1. host round trips: the state lives on the host; every step copies it to the device and back.
def round_trips():
    q, v = q_start.copy(), v_start.copy()
    for _ in range(args.steps):
        tau = -kd * v                                           # the controller, on the host
        cuda_batch.upload(q=q, v=v, tau=tau)                    # host -> device
        q_next, v_next = cu.step_cuda(cuda_batch, dt)           # new CUDA tensors
        q, v = q_next.cpu().numpy(), v_next.cpu().numpy()       # device -> host, and a synchronization
    return q, v


# ---- 2. device copies: the state lives on the device, but every step copies it into the batch's own arrays
# (upload_cuda), and every call returns new tensors.
def device_copies():
    q, v = torch.tensor(q_start, **f64), torch.tensor(v_start, **f64)
    for _ in range(args.steps):
        cuda_batch.upload_cuda(q=q, v=v, tau=-kd * v)           # device -> device
        q, v = cu.step_cuda(cuda_batch, dt)                     # new tensors: allocations
    torch.cuda.synchronize()
    return q.cpu().numpy(), v.cpu().numpy()


# ---- 3. bound, in place: the batch uses your tensors as its q, v and tau, and the step writes back into q and
# v. Since the outputs overlap the bound inputs, the call computes into its scratch and copies the result
# back: one device copy of q and v per step.
def bound_in_place():
    q, v = torch.tensor(q_start, **f64), torch.tensor(v_start, **f64)
    tau = torch.empty(N, nv, **f64)
    cuda_batch.bind(q=q, v=v, tau=tau)
    for _ in range(args.steps):
        torch.mul(v, -kd, out=tau)                              # the controller writes the bound tau
        cu.step_cuda(cuda_batch, dt, out=(q, v))
    cuda_batch.unbind()
    torch.cuda.synchronize()
    return q.cpu().numpy(), v.cpu().numpy()


# ---- 4. bound, two buffers: read one pair of tensors, write the other, and swap. No copy and no allocation;
# rebinding only changes pointers on the host.
def bound_ping_pong():
    q = [torch.tensor(q_start, **f64), torch.empty(N, model.nq, **f64)]
    v = [torch.tensor(v_start, **f64), torch.empty(N, nv, **f64)]
    tau = torch.empty(N, nv, **f64)
    cuda_batch.bind(tau=tau)
    for step in range(args.steps):
        now, after = step % 2, (step + 1) % 2
        cuda_batch.bind(q=q[now], v=v[now])
        torch.mul(v[now], -kd, out=tau)
        cu.step_cuda(cuda_batch, dt, out=(q[after], v[after]))
    cuda_batch.unbind()
    torch.cuda.synchronize()
    last = args.steps % 2
    return q[last].cpu().numpy(), v[last].cpu().numpy()


report = Report()
reference = round_trips()
for name, run in (("device copies", device_copies), ("binding in place", bound_in_place),
                  ("two bound buffers", bound_ping_pong)):
    q, v = run()
    report.small(max(np.abs(q - reference[0]).max(), np.abs(v - reference[1]).max()), 1e-12,
                 f"{name}: the trajectory of the host round trips")


# ---- speed: microseconds per step for the whole batch ------------------------------------------------------------
def microseconds_per_step(run):
    run()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.repetitions):
        run()
    end.record()
    torch.cuda.synchronize()
    return 1e3 * start.elapsed_time(end) / (args.repetitions * args.steps)


print(f"per step, {N} robots:")
for name, run, what in (("1. host round trips", round_trips, "q, v, tau over the bus, a sync"),
                        ("2. device copies", device_copies, "q, v, tau copied in; new tensors out"),
                        ("3. bound, in place", bound_in_place, "one device copy of q and v"),
                        ("4. bound, two buffers", bound_ping_pong, "no copy, no allocation")):
    print(f"  {name:24s} {microseconds_per_step(run):9.1f} us  ({what})")
sys.exit(report.finish())
