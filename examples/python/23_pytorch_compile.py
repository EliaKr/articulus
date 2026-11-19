"""torch.compile on a floating-base rollout: backpropagation through time of a Go2 whose base is an SE(3) pose,
stepped with at.aba and at.integrate through an at.Configuration, compiled into one graph with its backward pass.

Every articulus.torch op traces into torch.compile with no graph break: each native call becomes an op of the
`articulus` library (`torch.ops.articulus.*`) with a declared output shape, while eager calls run the same code
directly. The example checks that the compiled function gives the eager values and gradients, that it is one graph,
that batch sizes after the second reuse the dynamic graph, and times eager against compiled, on the CPU and on CUDA
(where Inductor needs Triton; without it, the "aot_eager" and "cudagraphs" backends compile the same graph)."""
import sys
import time

import numpy as np

import articulus as arti
from common import Report, load_robot, parse_args

args = parse_args("torch.compile on a floating-base rollout.", robots=("go2", "a1"),
                  options=[("robots", int, 64, "number of robots in the batch"),
                           ("steps", int, 20, "rollout length"),
                           ("repetitions", int, 10, "timing repetitions")])
try:
    import torch
    import articulus.torch as at
    import torch._dynamo
    from torch._dynamo.utils import counters
except ImportError:
    print("PyTorch is not installed: skipping")
    sys.exit(0)

model = load_robot(args.robot, True).model
nv, dt = model.nv, 1e-2
joints_neutral = arti.neutral(model)[7:]


def rollout_loss(xi, joints, v, taus):
    """The base starts at exp(xi); the loss wants it back at the identity, at rest, after the rollout. Each step is
    the forward dynamics, a velocity update in plain PyTorch, and the integration on the configuration manifold:
    the PyTorch code between the native calls is what compiling speeds up."""
    q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
    for k in range(taus.shape[0]):
        a = at.aba(model, q, v, taus[k])
        v = v + dt * a                                       # semi-implicit Euler: the velocity first,
        q = at.integrate(model, q, v, dt)                    # then the configuration, on SE(3) for the base
    base, joints = q.blocks()
    return at.log6(base).square().sum() + v.square().sum()


def fused_step_loss(xi, joints, v, taus):
    """The same rollout with at.step, which does ABA, the velocity update and the integration as one native call
    and one autograd node. In eager mode that is the fast way: it removes most of what compiling would remove.
    There is then little left for torch.compile to speed up, which is why the compiled function above uses
    at.aba and at.integrate."""
    q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
    for k in range(taus.shape[0]):
        q, v = at.step(model, q, v, taus[k], dt)
    base, joints = q.blocks()
    return at.log6(base).square().sum() + v.square().sum()


def inputs(robots, device="cpu"):
    generator = torch.Generator().manual_seed(robots)
    f64 = dict(dtype=torch.float64)
    xi = (0.1 * torch.randn(robots, 6, generator=generator, **f64)).to(device).requires_grad_()
    joints = torch.tensor(np.tile(joints_neutral, (robots, 1))).to(device).requires_grad_()
    v = torch.zeros(robots, nv, **f64).to(device)
    taus = (0.1 * torch.randn(args.steps, robots, nv, generator=generator, **f64)).to(device)
    return xi, joints, v, taus


def value_and_gradients(function, arguments):
    loss = function(*arguments)
    return (loss, *torch.autograd.grad(loss, arguments[:2]))   # gradients in xi and the joints


def largest_difference(results, references):
    return max((x - y).abs().max().item() for x, y in zip(results, references))


def per_call(function, arguments, device):
    value_and_gradients(function, arguments)                  # warm up (and compile)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.repetitions):
        value_and_gradients(function, arguments)
    if device == "cuda":
        torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - start) / args.repetitions


report = Report()
explanation = torch._dynamo.explain(rollout_loss)(*inputs(4))
report.check(explanation.graph_count == 1 and explanation.graph_break_count == 0,
             f"one graph, no graph break ({explanation.graph_count} graph, {explanation.graph_break_count} breaks)")

# ---- On the CPU, with Inductor ---------------------------------------------------------------------------------
print(f"{args.robot}: {args.steps} steps of BPTT, floating base, float64")
compiled = torch.compile(rollout_loss, fullgraph=True)
arguments = inputs(args.robots)
start = time.perf_counter()
result = value_and_gradients(compiled, arguments)
print(f"CPU: compiling forward and backward took {time.perf_counter() - start:.1f} s")
report.small(largest_difference(result, value_and_gradients(rollout_loss, arguments)), 1e-9,
             "CPU: the compiled values and gradients are the eager ones")

graphs = counters["stats"]["unique_graphs"]
for robots in (2 * args.robots, 3 * args.robots):           # the second size recompiles, dynamically
    value_and_gradients(compiled, inputs(robots))
report.check(counters["stats"]["unique_graphs"] == graphs + 1,
             "CPU: a second batch size compiles once more, and a third reuses it")
report.small(largest_difference(value_and_gradients(fused_step_loss, arguments),
                                value_and_gradients(rollout_loss, arguments)), 1e-9,
             "eager at.step gives the values and gradients of at.aba and at.integrate")

cpu_times = []
for robots in (1, args.robots):
    arguments = inputs(robots)
    cpu_times.append((robots, per_call(rollout_loss, arguments, "cpu"), per_call(fused_step_loss, arguments, "cpu"),
                      per_call(compiled, arguments, "cpu")))

# ---- On CUDA ---------------------------------------------------------------------------------------------------
cuda_times = []
if torch.cuda.is_available() and arti.cuda is not None:
    try:
        import triton  # noqa: F401
        backends = ["inductor", "aot_eager", "cudagraphs"]
    except ImportError:
        backends = ["aot_eager", "cudagraphs"]           # Inductor needs Triton for CUDA code
    arguments = inputs(args.robots, "cuda")
    reference = value_and_gradients(rollout_loss, arguments)
    report.small(largest_difference([x.cpu() for x in reference],
                                    value_and_gradients(rollout_loss, inputs(args.robots))), 1e-9,
                 "CUDA and the CPU agree")
    cuda_times.append(("eager", per_call(rollout_loss, arguments, "cuda")))
    for backend in backends:
        function = torch.compile(rollout_loss, fullgraph=True, backend=backend)
        report.small(largest_difference(value_and_gradients(function, arguments), reference), 1e-9,
                     f"CUDA, {backend}: the compiled values and gradients are the eager ones")
        cuda_times.append((backend, per_call(function, arguments, "cuda")))
else:
    print("no CUDA build or device available: the CUDA part is skipped")

# ---- speed: milliseconds per forward and backward -------------------------------------------------------------
print("CPU, ms per forward and backward:")
for robots, eager_ms, step_ms, compiled_ms in cpu_times:
    print(f"  {robots:5d} robots: eager {eager_ms:7.2f}, eager at.step {step_ms:7.2f}, "
          f"compiled (Inductor) {compiled_ms:7.2f} ({eager_ms / compiled_ms:.1f}x)")
if cuda_times:
    print(f"CUDA, {args.robots} robots, ms per forward and backward:")
    for name, ms in cuda_times:
        print(f"  {name:10s} {ms:8.2f}")
sys.exit(report.finish())
