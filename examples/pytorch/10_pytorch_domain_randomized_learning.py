"""Backpropagation through time with domain randomization: a batch of Pandas, each with its own
masses, gravity, armature, damping and friction, learns open-loop torques to track a smooth 3-D
sinusoidal end-effector trajectory while closing the gripper. Everything differentiable here is
analytical: `at.aba`, `at.rnea`, `at.frame_placement` and `at.frame_velocity` run closed-form VJPs,
not a trace of the computation.

It then shows the rest of what `articulus.torch` offers for this kind of training: the same values
for all robots, set on the model; a reset of some robots; forward-mode tangents from the analytical
JVPs; and a domain-randomized floating-base Go2 batch through `at.Configuration` and
`at.constrained_step`. Runs on the GPU when there is one and `--device` allows it."""
import gc
import sys

import numpy as np

from common import Report, default_frame, load_robot, parse_args

try:
    import torch
    import torch.autograd.forward_ad as fwad
except ImportError:
    print("PyTorch is not installed (pip install torch): skipping this example.")
    sys.exit(0)

import articulus as arti
import articulus.torch as at


def nominal_inertias(model):
    bodies = range(model.num_bodies)
    return (np.array([model.inertia(body).mass for body in bodies]),
            np.array([model.inertia(body).com for body in bodies]),
            np.array([model.inertia(body).inertia_com for body in bodies]))


# --8<-- [start:randomize]
def randomize(workspace, model, count, rng, robots=None):
    """Upload new parameters for `robots`, or for all of them. Arrays have the batch first."""
    mass, com, inertia_com = nominal_inertias(model)
    scale = rng.uniform(0.8, 1.2, (count, model.num_bodies))
    at.upload_inertias(workspace, scale * mass, np.broadcast_to(com, (count, *com.shape)),
                       scale[..., None, None] * inertia_com, robots=robots)
    at.upload_gravity(workspace, np.column_stack(
        [rng.uniform(-0.3, 0.3, count), rng.uniform(-0.3, 0.3, count), rng.uniform(-10.2, -9.4, count)]),
        robots=robots)
    at.upload_armature(workspace, rng.uniform(0.01, 0.1, (count, model.nv)), robots=robots)
    at.upload_damping(workspace, rng.uniform(0.5, 2.0, (count, model.nv)), robots=robots)
    at.upload_friction(workspace, rng.uniform(0.05, 0.2, (count, model.nv)),
                       np.full((count, model.nv), 0.2), robots=robots)
# --8<-- [end:randomize]


# --8<-- [start:rollout]
def rollout(model, workspace, frame, torques, q0, target_traj, grip_traj, dt):
    """Semi-implicit Euler under gravity compensation plus learned torques, tracking a 3-D
    sinusoidal end-effector trajectory while closing the gripper."""
    q, v = q0, torch.zeros_like(q0)
    zero = torch.zeros_like(q0)
    steps = torques.shape[0]
    loss = torch.zeros((), dtype=q0.dtype, device=q0.device)
    distance = torch.zeros(q0.shape[0], dtype=q0.dtype, device=q0.device)
    tau_scale = torch.ones(1, q0.shape[1], dtype=q0.dtype, device=q0.device)
    tau_scale[:, 7:] = 0.02
    for t in range(steps):
        gravity = at.rnea(model, q, zero, zero, workspace=workspace)
        v = v + dt * at.aba(model, q, v, gravity + torques[t] * tau_scale, workspace=workspace)
        q = q + dt * v
        _, position = at.frame_placement(model, q, frame, workspace=workspace)
        d2 = ((position - target_traj[t]) ** 2).sum(dim=-1)
        distance = distance + d2 / steps
        loss = loss + (d2.mean() + 0.4 * ((q[:, 7:] - grip_traj[t]) ** 2).mean()) / steps
    twist = at.frame_velocity(model, q, v, frame, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED,
                              workspace=workspace)
    return loss + 1e-3 * (twist ** 2).sum(dim=-1).mean() + 1e-6 * (torques ** 2).mean(), distance
# --8<-- [end:rollout]


def main():
    args = parse_args("Backpropagate through time on a batch of randomized robots.",
                      robots=("panda",),
                      options=[("seed", int, 3, "random seed"),
                               ("batch", int, 64, "robots, each with its own parameters"),
                               ("rollout-steps", int, 48, "dynamics steps per rollout"),
                               ("dt", float, 0.025, "integration time step [s]"),
                               ("epochs", int, 120, "Adam epochs"),
                               ("lr", float, 0.7, "Adam learning rate on the torques [N m]"),
                               ("device", str, "auto", "cpu, cuda, or auto")])
    report = Report()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and arti.cuda is not None and arti.cuda.is_available() else "cpu"
    device = torch.device("cuda:0" if device == "cuda" else device)

    model = load_robot(args.robot, False).model
    nv, count = model.nv, args.batch
    frame = model.frame_index(default_frame(args.robot))
    print(f"{args.robot}: nv={nv}, {count} robots, {args.rollout_steps} steps, on {device}")

    # ---- a workspace of its own, with parameters for every robot --------------------------------
    workspace = at.make_workspace(model, count, device=device)
    randomize(workspace, model, count, rng)
    print(f"per-robot parameters hold {workspace.parameter_override_bytes / 1024:.0f} KiB")
    if device.type == "cpu":
        report.check(workspace.uses_external_team or at._find_openmp_parallel(torch)[0] is None,
                     "the work runs on PyTorch's own threads, when PyTorch uses OpenMP")

    q0 = torch.tensor(0.5 * (model.lower_q_limits + model.upper_q_limits), dtype=torch.float64,
                      device=device).expand(count, nv).clone()
    q0[:, :7] += torch.tensor(rng.uniform(-0.1, 0.1, (count, 7)), dtype=torch.float64, device=device)
    q0[:, 7:] = 0.04  # start grippers open
    with torch.no_grad():
        _, start = at.frame_placement(model, q0, frame, workspace=workspace)
    t_grid = torch.linspace(0.0, 1.0, args.rollout_steps, dtype=torch.float64, device=device)
    env = torch.sin(np.pi * t_grid)
    target_traj = start.unsqueeze(0).repeat(args.rollout_steps, 1, 1)
    target_traj[:, :, 1] += 0.16 * (torch.sin(2.0 * np.pi * t_grid) * env)[:, None]
    target_traj[:, :, 2] += 0.10 * (env ** 2)[:, None]
    grip_traj = 0.04 - 0.035 * t_grid

    # ---- the analytical gradient of the whole rollout, against a finite difference --------------
    torques = torch.tensor(rng.uniform(-2, 2, (args.rollout_steps, count, nv)), dtype=torch.float64,
                           device=device, requires_grad=True)
    loss, _ = rollout(model, workspace, frame, torques, q0, target_traj, grip_traj, args.dt)
    loss.backward()
    direction = torch.tensor(rng.uniform(-1, 1, torques.shape), dtype=torch.float64, device=device)
    step = 1e-6
    with torch.no_grad():
        plus, _ = rollout(model, workspace, frame, torques + step * direction, q0, target_traj, grip_traj, args.dt)
        minus, _ = rollout(model, workspace, frame, torques - step * direction, q0, target_traj, grip_traj, args.dt)
    difference = float((plus - minus) / (2 * step))
    analytical = float((torques.grad * direction).sum())
    report.check(abs(difference) > 1e-6, f"the rollout's directional derivative is not trivial: {difference:.4g}")
    report.small(abs(analytical - difference) / abs(difference), 1e-5,
                 "the rollout's gradient matches a finite difference, relatively")

    # ---- backpropagation through time -----------------------------------------------------------
    torques = torch.zeros(args.rollout_steps, count, nv, dtype=torch.float64, device=device,
                          requires_grad=True)
    optimizer = torch.optim.Adam([torques], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.1)
    losses = []
    for _ in range(args.epochs):
        optimizer.zero_grad()
        loss, distance = rollout(model, workspace, frame, torques, q0, target_traj, grip_traj, args.dt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([torques], 50.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
    final = distance.detach().sqrt().max().item()
    print(f"loss {losses[0]:.5g} -> {losses[-1]:.5g}; worst robot mean error {100 * final:.2f} cm")
    report.check(losses[-1] < 0.1 * losses[0], "training reduces the loss by over 10 times")

    # ---- a reset of some robots: run backward first, since a graph needs its own parameters -----
    stale, _ = rollout(model, workspace, frame, torques[:1], q0, target_traj[:1], grip_traj[:1], args.dt)
    finished = [0, count // 2]
    randomize(workspace, model, len(finished), rng, robots=finished)
    try:
        stale.backward()
        report.check(False, "backward after an upload raises an error")
    except RuntimeError as error:
        report.check("parameters changed" in str(error), "backward after an upload raises an error")

    # ---- the same values for all robots belong on the model: no per-robot memory, no workspace --
    shared = model.with_armature(np.full(nv, 0.05)).with_damping(np.full(nv, 1.0)).with_friction(np.full(nv, 0.1), 0.2)
    q = q0.detach().clone().requires_grad_(True)
    v = torch.zeros(count, nv, dtype=torch.float64, device=device, requires_grad=True)
    tau = torch.ones(count, nv, dtype=torch.float64, device=device)
    acceleration = at.aba(shared, q, v, tau)
    inverse = at.rnea(shared, q, v, acceleration.detach())
    report.small(float((inverse - tau).detach().abs().max().item()), 1e-9, "RNEA inverts ABA with the model's values")

    # ---- forward mode: tangents from the analytical JVP, equal to the VJP's adjoint -------------
    dq = torch.tensor(rng.uniform(-1, 1, (count, nv)), dtype=torch.float64, device=device)
    with fwad.dual_level():
        _, tangent = fwad.unpack_dual(at.aba(shared, fwad.make_dual(q.detach(), dq), v.detach(), tau))
    weight = torch.tensor(rng.uniform(-1, 1, (count, nv)), dtype=torch.float64, device=device)
    q.grad = None
    (at.aba(shared, q, v.detach(), tau) * weight).sum().backward()
    report.small(abs(float((q.grad * dq).sum() - (tangent * weight).sum())), 1e-8,
                 "the JVP and the VJP of ABA agree")

    # ---- a floating base: foot poses and the center of mass through at.Configuration ------------
    go2 = load_robot("go2", True).model
    foot = go2.frame_index(default_frame("go2"))
    xi = torch.tensor(rng.uniform(-0.2, 0.2, (count, 6)), dtype=torch.float64, device=device,
                      requires_grad=True)
    joints = torch.tensor(rng.uniform(-0.3, 0.3, (count, go2.nv - 6)), dtype=torch.float64,
                          device=device, requires_grad=True)
    # --8<-- [start:manifold]
    configuration = at.Configuration(go2)
    configuration[1] = at.SE3.exp(xi)
    for index, body in enumerate(range(2, go2.num_bodies)):
        configuration[body] = joints[:, index:index + 1]
    pose = at.frame_pose(go2, configuration, foot)
    target_pose = at.SE3.exp(torch.zeros(count, 6, dtype=torch.float64, device=device))
    residual = at.log6(pose, target_pose)
    com = at.center_of_mass(go2, configuration)
    objective = (residual ** 2).sum() + (com[:, 2] ** 2).sum()
    objective.backward()
    # --8<-- [end:manifold]
    report.check(float(xi.grad.abs().max()) > 0 and float(joints.grad.abs().max()) > 0,
                 "a foot's pose and the center of mass differentiate through at.Configuration")

    # ---- domain-randomized floating-base Go2 batch rollout through at.constrained_step ----------
    go2_ws = at.make_workspace(go2, count, device=device)
    randomize(go2_ws, go2, count, rng)
    feet = [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR")]
    go2_contacts = arti.ContactSet(
        go2, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
    )
    go2_settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=100.0, Kd=20.0)
    q_go2_st = np.asarray(arti.neutral(go2), dtype=np.float64).copy()
    for leg in ("FL", "FR", "RL", "RR"):
        q_go2_st[go2.q_index[go2.body_index(f"{leg}_thigh")]] = 0.75
        q_go2_st[go2.q_index[go2.body_index(f"{leg}_calf")]] = -1.50
    _, fr_g0 = arti.forward_frame_kinematics(go2, q_go2_st)
    q_go2_st[6] = -float(fr_g0[go2.frame_index(feet[0])][2, 3])
    q_go2_0 = torch.tensor(np.repeat(q_go2_st[None], count, axis=0), dtype=torch.float64, device=device)
    with torch.no_grad():
        qc_g = at.Configuration.from_blocks(go2, at.SE3.from_value(q_go2_0[:, :7]), q_go2_0[:, 7:])
        vc_g = torch.zeros(count, go2.nv, dtype=torch.float64, device=device)
        z_g6 = torch.zeros(count, 6, dtype=torch.float64, device=device)
        for _ in range(10):
            _, qj_g = qc_g.blocks()
            tau_g = torch.cat([z_g6, (38.0 * (q_go2_0[:, 7:] - qj_g) - 3.2 * vc_g[:, 6:]).clamp(-35.0, 35.0)], dim=1)
            qc_g, vc_g, _ = at.constrained_step(go2, go2_contacts, qc_g, vc_g, tau_g, 0.005,
                                                settings=go2_settings, workspace=go2_ws)
    report.check(bool(torch.isfinite(vc_g).all().item()),
                 "domain-randomized floating-base Go2 batch steps cleanly through at.constrained_step")

    # ---- forward mode through the same Configuration, and the Jacobian's own derivative ----------
    dxi = torch.tensor(rng.uniform(-1, 1, (count, 6)), dtype=torch.float64, device=device)
    with fwad.dual_level():
        dual = at.Configuration(go2)
        dual[1] = at.SE3.exp(fwad.make_dual(xi.detach(), dxi))
        for index, body in enumerate(range(2, go2.num_bodies)):
            dual[body] = joints[:, index:index + 1].detach()
        _, com_tangent = fwad.unpack_dual(at.center_of_mass(go2, dual))
    weight = torch.tensor(rng.uniform(-1, 1, (count, 3)), dtype=torch.float64, device=device)
    xi.grad = None
    repeated = at.Configuration(go2)
    repeated[1] = at.SE3.exp(xi)
    for index, body in enumerate(range(2, go2.num_bodies)):
        repeated[body] = joints[:, index:index + 1].detach()
    (at.center_of_mass(go2, repeated) * weight).sum().backward()
    report.small(abs(float((xi.grad * dxi).sum() - (com_tangent * weight).sum())), 1e-8,
                 "forward and reverse mode agree through at.Configuration")

    jacobian_q = q0.detach().clone().requires_grad_(True)
    jacobian = at.frame_jacobian(model, jacobian_q, frame)
    (jacobian ** 2).sum().backward()
    report.check(float(jacobian_q.grad.abs().max()) > 0, "the end effector's Jacobian is differentiable")

    return report.finish()


# Keep tensors and workspaces scoped to main() so CUDA/PyTorch resources are released before exit.
status = main()
gc.collect()
sys.exit(status)
