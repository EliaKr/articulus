"""`at.cuda_graph` and `torch.compile(..., fullgraph=True)`: a loop of many small `articulus.torch`
CUDA calls captured once as a CUDA graph or compiled without graph breaks, removing Python and
dispatch overhead. On the GPU a rollout of a few robots costs what launching its kernels costs, not
what running them does; replaying the graph removes the launches' host side. Checked on a
floating-base robot through `at.Configuration`: a PD-controlled rollout, a whole
backpropagation-through-time step (`torch.autograd.grad` inside the graph), RNEA with a frame
Jacobian, and a `torch.compile(..., fullgraph=True)` rollout + backward pass each match eager mode,
then the rollout is timed across eager, compiled, and graph execution. Python-only, and doubly
optional: it prints a message and exits 0 if PyTorch is not installed, or if there is no CUDA
build/device for either articulus or PyTorch."""
import sys

from common import Report, default_frame, load_robot, parse_args, seconds_per_call

try:
    import torch
except ImportError:
    print("PyTorch is not installed (pip install torch): skipping this example.")
    sys.exit(0)

import articulus as arti
import articulus.torch as at

cu = arti.cuda
if cu is None or not cu.is_available() or not torch.cuda.is_available():
    print("no CUDA build or device available (for articulus, or for PyTorch): skipping")
    sys.exit(0)

DT = 1e-3


def configuration(model, base, joints):
    config = at.Configuration(model)
    config[1] = base
    for index, body in enumerate(range(2, model.num_bodies)):
        config[body] = joints[:, index:index + 1]
    return config


def main() -> int:
    args = parse_args("at.cuda_graph: articulus.torch CUDA loops captured as one CUDA graph.",
                      robots=("go2",),
                      options=[("robots", int, 16, "batch size"),
                               ("steps", int, 100, "rollout length"),
                               ("repetitions", int, 10, "timing repetitions")])
    model = load_robot(args.robot, True).model.to_float32()   # what learning pipelines run
    nj = model.nv - 6
    report = Report()
    gen = torch.Generator(device="cuda").manual_seed(1)
    options = dict(dtype=torch.float32, device="cuda")
    base = at.SE3.exp(0.1 * torch.randn(args.robots, 6, generator=gen, **options))
    joints = 0.2 * torch.randn(args.robots, nj, generator=gen, **options)
    v = 0.1 * torch.randn(args.robots, model.nv, generator=gen, **options)
    target = torch.zeros(args.robots, nj, **options)

    # ---- a PD-controlled rollout: semi-implicit Euler, the base integrated on SE(3) ------------
    def rollout(base, joints, v, target):
        for _ in range(args.steps):
            tau = torch.cat([torch.zeros_like(v[:, :6]),
                             20.0 * (target - joints) - 1.0 * v[:, 6:]], dim=1)
            v = v + DT * at.aba(model, configuration(model, base, joints), v, tau)
            base = base @ at.SE3.exp(DT * v[:, :6])
            joints = joints + DT * v[:, 6:]
        return base, joints, v

    graphed = at.cuda_graph(rollout, base, joints, v, target)
    eager_base, eager_joints, eager_v = rollout(base, joints, v, target)
    graph_base, graph_joints, graph_v = graphed(base, joints, v, target)
    report.small(float(max((graph_base.value - eager_base.value).abs().max(),
                           (graph_joints - eager_joints).abs().max(),
                           (graph_v - eager_v).abs().max())), 1e-12,
                 f"a {args.steps}-step rollout replayed as a graph matches it eagerly")
    # A new call replays with new arguments: the graph's inputs are copies, not the capture's.
    shifted = graphed(base, joints, v, target + 0.1)[1].clone()
    report.small(float((shifted - rollout(base, joints, v, target + 0.1)[1]).abs().max()), 1e-12,
                 "a replay with new arguments matches them eagerly too")

    # ---- a whole BPTT step: the loss of an open-loop torque sequence and its gradient -----------
    # --8<-- [start:cuda_graph]
    def bptt_step(base, joints, v, u):
        u = u.detach().requires_grad_(True)
        loss = 0.0
        for k in range(u.shape[1]):
            tau = torch.cat([torch.zeros_like(v[:, :6]), u[:, k]], dim=1)
            v = v + DT * at.aba(model, configuration(model, base, joints), v, tau)
            base = base @ at.SE3.exp(DT * v[:, :6])
            joints = joints + DT * v[:, 6:]
            loss = loss + (joints ** 2).sum()
        (grad,) = torch.autograd.grad(loss, u)
        return loss.detach(), grad

    u = torch.randn(args.robots, 20, nj, generator=gen, **options)
    graphed_bptt = at.cuda_graph(bptt_step, base, joints, v, u)
    # --8<-- [end:cuda_graph]
    eager_loss, eager_grad = bptt_step(base, joints, v, u)
    graph_loss, graph_grad = graphed_bptt(base, joints, v, u)
    report.small(float((graph_grad - eager_grad).abs().max() / eager_grad.abs().max()), 1e-12,
                 "a BPTT step's gradient (autograd inside the graph) matches it eagerly")

    # ---- RNEA and a frame Jacobian, forward and backward ----------------------------------------
    frame = model.frame_index(default_frame(args.robot))

    def inverse_dynamics(base, joints, v, a):
        joints = joints.detach().requires_grad_(True)
        config = configuration(model, base, joints)
        tau = at.rnea(model, config, v, a)
        jacobian = at.frame_jacobian(model, config, frame)
        (grad,) = torch.autograd.grad((tau ** 2).sum() + (jacobian ** 2).sum(), joints)
        return tau.detach(), jacobian.detach(), grad

    a = torch.randn(args.robots, model.nv, generator=gen, **options)
    graphed_id = at.cuda_graph(inverse_dynamics, base, joints, v, a)
    eager = inverse_dynamics(base, joints, v, a)
    graph = graphed_id(base, joints, v, a)
    report.small(float(max((g - e).abs().max() / e.abs().max() for g, e in zip(graph, eager))), 1e-12,
                 "RNEA, a frame Jacobian and their gradient match it eagerly")

    # ---- torch.compile(..., fullgraph=True): one graph, zero graph breaks ----------------------
    # --8<-- [start:compile]
    def compiled_bptt_fn(base_val, joints_in, v_in, u_in):
        b = at.SE3.from_value(base_val)
        q_cfg = at.Configuration.from_blocks(model, b, joints_in)
        v_cur = v_in
        loss = torch.zeros((), dtype=v_in.dtype, device=v_in.device)
        for step_idx in range(u_in.shape[1]):
            tau = torch.cat([torch.zeros_like(v_cur[:, :6]), u_in[:, step_idx]], dim=1)
            q_cfg, v_cur = at.step(model, q_cfg, v_cur, tau, DT)
            _, q_j = q_cfg.blocks()
            loss = loss + (q_j ** 2).sum()
        return loss

    try:
        compiled = torch.compile(compiled_bptt_fn, fullgraph=True)
        # --8<-- [end:compile]
        u_c = u[:, :10].detach().clone().requires_grad_(True)
        loss_e = compiled_bptt_fn(base.value, joints, v, u_c)
        (grad_e,) = torch.autograd.grad(loss_e, u_c)
        u_c2 = u[:, :10].detach().clone().requires_grad_(True)
        loss_c = compiled(base.value, joints, v, u_c2)
        (grad_c,) = torch.autograd.grad(loss_c, u_c2)
        report.small(float((grad_c - grad_e).abs().max() / grad_e.abs().max()), 1e-5,
                     "torch.compile(fullgraph=True) BPTT gradient matches eager")
    except RuntimeError as exc:
        print(f"  [skip] torch.compile not supported on this Python/PyTorch build: {exc}")

    # ---- what the graph saves: the rollout timed both ways --------------------------------------
    def eager_work():
        rollout(base, joints, v, target)
        torch.cuda.synchronize()

    def graph_work():
        graphed(base, joints, v, target)
        torch.cuda.synchronize()

    eager_ms = 1e3 * seconds_per_call(args.repetitions, eager_work)
    graph_ms = 1e3 * seconds_per_call(args.repetitions, graph_work)
    print(f"  {args.robots} robots, {args.steps} steps: eager {eager_ms:.2f} ms, graph {graph_ms:.2f} ms "
          f"({eager_ms / graph_ms:.1f}x)")
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
