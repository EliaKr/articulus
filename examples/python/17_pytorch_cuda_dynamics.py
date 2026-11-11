"""The CUDA path of `articulus.torch`: `at.aba`/`at.rnea` on a CUDA `torch.Tensor` stay on the
GPU end to end -- uploaded, computed and downloaded without ever leaving device memory, enqueued
on PyTorch's own current CUDA stream -- instead of `articulus.torch`'s CPU path, which round-trips
every call through numpy. Same functions, same call signature; only the tensors' device changes.
Checked against the CPU path for correctness, against a finite difference of the loss with
`torch.autograd.gradcheck` for the gradient, and timed per robot at a large batch size against the
CPU path. A second part repeats the correctness/gradient checks for a floating-base model through
`at.Configuration`: one built from CUDA tensors (e.g. `at.SE3.exp(xi.cuda())`) is CUDA-resident like
a plain CUDA tensor `q`; one built on the CPU is refused next to CUDA `v`/`tau` (nothing moves
between devices implicitly) and is moved explicitly with `Configuration.to("cuda")`, which keeps
the gradient flowing back to its CPU blocks. Python-only, and doubly optional: it prints a message
and exits 0 if PyTorch is not installed (like example 15), or if there is no CUDA build/device for
either articulus or PyTorch (like example 09)."""
import gc
import sys

import numpy as np

from common import Report, load_robot, parse_args, random_states, seconds_per_call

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


def main() -> int:
    args = parse_args("The CUDA path of articulus.torch: at.aba/at.rnea on CUDA tensors.",
                      robots=("panda",),
                      options=[("robots", int, 16384, "batch size for the correctness/timing check"),
                               ("repetitions", int, 20, "timing repetitions"),
                               ("cpu-threads", int, 1, "CPU worker threads for the CPU-path timing"),
                               ("threads-per-block", int, 0, "CUDA threads per block (0 = occupancy-based)")])
    robot = load_robot(args.robot, False)   # fixed base: nq == nv, plain tensors (no Configuration)
    model = robot.model
    nv = model.nv
    report = Report()

    # ---- correctness: the CUDA path matches the CPU path, at the large batch size ----------
    q_native, v_native, tau_native = random_states(model, args.robots)   # (nv, N) batch-last
    q_cpu = torch.tensor(q_native.T, dtype=torch.float64)
    v_cpu = torch.tensor(v_native.T, dtype=torch.float64)
    tau_cpu = torch.tensor(tau_native.T, dtype=torch.float64)
    q_cuda, v_cuda, tau_cuda = q_cpu.cuda(), v_cpu.cuda(), tau_cpu.cuda()

    a_cpu = at.aba(model, q_cpu, v_cpu, tau_cpu, threads=args.cpu_threads)
    a_cuda = at.aba(model, q_cuda, v_cuda, tau_cuda, threads_per_block=args.threads_per_block)
    report.small(float((a_cpu - a_cuda.cpu()).abs().max()), 1e-9,
                 f"at.aba on CUDA matches the CPU path ({args.robots} robots)")

    tau_cpu2 = at.rnea(model, q_cpu, v_cpu, a_cpu, threads=args.cpu_threads)
    tau_cuda2 = at.rnea(model, q_cuda, v_cuda, a_cuda, threads_per_block=args.threads_per_block)
    report.small(float((tau_cpu2 - tau_cuda2.cpu()).abs().max()), 1e-9,
                 f"at.rnea on CUDA matches the CPU path ({args.robots} robots)")

    # ---- the gradient is correct: a finite difference of the loss, the same methodology as --
    # ---- examples 14/15/16 (torch.autograd.gradcheck), now exercised on CUDA tensors --------
    small_batch = 4
    rng = np.random.default_rng(1)
    qg, vg, taug = (torch.tensor(rng.uniform(-1, 1, (small_batch, nv)), dtype=torch.float64,
                                 device="cuda", requires_grad=True) for _ in range(3))
    ok = torch.autograd.gradcheck(lambda q, v, tau: at.aba(model, q, v, tau), (qg, vg, taug),
                                  eps=1e-6, atol=1e-4, raise_exception=False)
    report.check(ok, "loss.backward() through at.aba on CUDA matches a finite difference  "
                 "[torch.autograd.gradcheck]")

    # ---- Configuration (floating base): the mixed case, dispatched to CUDA by v/tau's own --
    # ---- device, since a CPU-built manifold block keeps assemble()'s (value, carrier) CPU ---
    floating = arti.Model()
    base = floating.add_free_floating_base(
        "base", arti.Inertia(2.0, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
    leg_inertia = arti.Inertia(0.7, np.array([0.05, 0, 0]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    floating.add_body("leg0", base, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), placement,
                      leg_inertia)
    floating.add_body("leg1", base, arti.Joint.revolute(np.array([1.0, 0.0, 0.0])), placement,
                      leg_inertia)

    def build_floating_config(xi, a0, a1):
        config = at.Configuration(floating)
        config[1] = at.SE3.exp(xi)
        config[2] = a0
        config[3] = a1
        return config

    small_batch = 4
    xi = torch.tensor(rng.uniform(-1, 1, (small_batch, 6)), dtype=torch.float64,
                      requires_grad=True)
    a0 = torch.tensor(rng.uniform(-1, 1, (small_batch, 1)), dtype=torch.float64,
                      requires_grad=True)
    a1 = torch.tensor(rng.uniform(-1, 1, (small_batch, 1)), dtype=torch.float64,
                      requires_grad=True)
    v_float = torch.tensor(rng.uniform(-1, 1, (small_batch, floating.nv)), dtype=torch.float64)
    tau_float = torch.tensor(rng.uniform(-1, 1, (small_batch, floating.nv)), dtype=torch.float64)

    a_floating_cpu = at.aba(floating, build_floating_config(xi, a0, a1), v_float, tau_float)
    try:
        at.aba(floating, build_floating_config(xi, a0, a1), v_float.cuda(), tau_float.cuda())
        refused = False
    except ValueError:
        refused = True
    report.check(refused, "a CPU Configuration with CUDA v/tau is refused (no implicit copies)")

    # ---- Configuration (floating base): moved to CUDA explicitly, gradients back to the CPU ----
    a_moved = at.aba(floating, build_floating_config(xi, a0, a1).to("cuda"), v_float.cuda(),
                     tau_float.cuda())
    report.small(float((a_floating_cpu.detach() - a_moved.detach().cpu()).abs().max()),
                 1e-9, "at.aba(Configuration.to('cuda')) matches the CPU path")

    ok_config = torch.autograd.gradcheck(
        lambda xi, a0, a1, v, tau: at.aba(floating, build_floating_config(xi, a0, a1).to("cuda"),
                                          v, tau),
        (xi, a0, a1, v_float.cuda().requires_grad_(True), tau_float.cuda().requires_grad_(True)),
        eps=1e-6, atol=1e-4, raise_exception=False)
    report.check(ok_config,
                 "loss.backward() through Configuration.to('cuda') and at.aba reaches the CPU "
                 "xi/a0/a1 and matches a finite difference  [torch.autograd.gradcheck]")

    # ---- Configuration (floating base) built on CUDA: every block CUDA, nothing crosses -------
    def build_floating_config_cuda(xi, a0, a1):
        config = at.Configuration(floating)
        config[1] = at.SE3.exp(xi)
        config[2] = a0
        config[3] = a1
        return config

    xi_cuda = xi.detach().cuda().requires_grad_(True)
    a0_cuda = a0.detach().cuda().requires_grad_(True)
    a1_cuda = a1.detach().cuda().requires_grad_(True)
    config_cuda = build_floating_config_cuda(xi_cuda, a0_cuda, a1_cuda)
    value_cuda, carrier_cuda = config_cuda.assemble()
    report.check(value_cuda.is_cuda and carrier_cuda.is_cuda,
                 "Configuration.assemble() is CUDA-resident when every block is CUDA")

    a_all_cuda = at.aba(floating, config_cuda, v_float.cuda(), tau_float.cuda())
    report.check(a_all_cuda.is_cuda, "at.aba(Configuration) stays CUDA end to end in this case")
    report.small(float((a_floating_cpu.detach() - a_all_cuda.detach().cpu()).abs().max()),
                 1e-9, "at.aba(all-CUDA Configuration) matches the CPU path")

    ok_config_cuda = torch.autograd.gradcheck(
        lambda xi, a0, a1, v, tau: at.aba(floating, build_floating_config_cuda(xi, a0, a1), v, tau),
        (xi_cuda, a0_cuda, a1_cuda, v_float.cuda().requires_grad_(True),
         tau_float.cuda().requires_grad_(True)),
        eps=1e-6, atol=1e-4, raise_exception=False)
    report.check(ok_config_cuda,
                 "loss.backward() through at.aba(all-CUDA Configuration) reaches xi/a0/a1 and "
                 "matches a finite difference  [torch.autograd.gradcheck]")

    # ---- speed: CPU vs CUDA, per robot, at the large batch size ----------------------------
    def cpu_work():
        at.aba(model, q_cpu, v_cpu, tau_cpu, threads=args.cpu_threads)

    def cuda_work():
        at.aba(model, q_cuda, v_cuda, tau_cuda, threads_per_block=args.threads_per_block)
        torch.cuda.synchronize()

    cpu_us = 1e6 * seconds_per_call(args.repetitions, cpu_work) / args.robots
    cuda_us = 1e6 * seconds_per_call(args.repetitions, cuda_work) / args.robots
    print(f"at.aba per robot over {args.robots} robots: CPU (threads={args.cpu_threads}) "
          f"{cpu_us:.4f} us, CUDA {cuda_us:.4f} us")
    report.check(cuda_us < cpu_us,
                 f"CUDA is faster per robot at {args.robots} robots ({cpu_us:.3g} -> {cuda_us:.3g} us)")

    return report.finish()


# Everything that creates a Model/Workspace/Batch lives inside main(), not at module scope -- see
# docs/python.md's "Differentiable dynamics (PyTorch)" and example 16's own comment on why.
status = main()
gc.collect()
sys.exit(status)
