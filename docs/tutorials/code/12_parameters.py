# Tutorial 12: different parameters for every robot of a batch. Run from the repository root.
# --8<-- [start:setup]
import numpy as np
import articulus as arti
import articulus.batch as batch

model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
nv, nb = model.nv, model.num_bodies
robots = 64
rng = np.random.default_rng(0)
Q = np.stack([arti.random_configuration(model, seed=i) for i in range(robots)])
V = rng.standard_normal((robots, nv))
TAU = rng.standard_normal((robots, nv))
# --8<-- [end:setup]

# --8<-- [start:shared]
# The same values for every robot: a new model
moon = model.with_gravity(np.array([0.0, 0.0, -1.62]))
geared = model.with_armature(np.full(nv, 0.01))
# --8<-- [end:shared]

# --8<-- [start:upload]
ws = batch.BatchWorkspace(model, batch_size=robots)

# Every body's inertia, robot by robot: masses +-20%, the rest scaled with them
mass = np.array([model.inertia(b).mass for b in range(nb)])                  # (nb,)
com = np.array([model.inertia(b).com for b in range(nb)])                    # (nb, 3)
inertia_com = np.array([model.inertia(b).inertia_com for b in range(nb)])    # (nb, 3, 3)
scale = rng.uniform(0.8, 1.2, (robots, nb))
ws.upload_inertias(mass * scale,                                             # (robots, nb)
                   np.repeat(com[None], robots, axis=0),                      # (robots, nb, 3)
                   inertia_com * scale[:, :, None, None])                    # (robots, nb, 3, 3)

gravity = np.zeros((robots, 3))
gravity[:, 2] = rng.uniform(-10.5, -9.0, robots)
ws.upload_gravity(gravity)                                                   # (robots, 3)
damping = rng.uniform(0.0, 0.1, (robots, nv))
ws.upload_damping(damping)                                                   # (robots, nv)

A = batch.aba(ws, Q, V, TAU)    # every robot with its own values
# --8<-- [end:upload]

# --8<-- [start:check]
# Robot 3 is the single-robot ABA of a model with robot 3's values
inertias = [arti.Inertia(mass[b] * scale[3, b], com[b], inertia_com[b] * scale[3, b]) for b in range(nb)]
robot3 = model.with_inertias(inertias).with_gravity(gravity[3]).with_damping(damping[3])
print(np.allclose(A[3], arti.aba(robot3, Q[3], V[3], TAU[3])))   # True
# --8<-- [end:check]

# --8<-- [start:reset]
# Episodes end at different times: new values for some robots, the others keep theirs
done = [2, 7, 11]
new_gravity = np.tile([0.0, 0.0, -9.81], (len(done), 1))                   # (len(done), 3)
ws.upload_gravity(new_gravity, robots=done)

ws.clear_parameter_overrides()                # back to the model's values for every robot
print(np.allclose(batch.aba(ws, Q, V, TAU)[3], arti.aba(model, Q[3], V[3], TAU[3])))   # True
# --8<-- [end:reset]

# --8<-- [start:derivatives]
# The state derivatives use each robot's values too
ws.upload_gravity(gravity)
A_in = rng.standard_normal((robots, nv))
dtau_dq, dtau_dv = batch.rnea_derivatives(ws, Q, V, A_in)
print(np.allclose(dtau_dq[3], arti.rnea_derivatives(model.with_gravity(gravity[3]), Q[3], V[3], A_in[3])[0]))  # True
ws.clear_parameter_overrides()
# --8<-- [end:derivatives]

# --8<-- [start:param_diff]
# Differentiate with respect to model parameters (matrix-free JVP & VJP)
dq = np.zeros((robots, nv))
dv = np.zeros((robots, nv))
dtau = np.zeros((robots, nv))
pt = {
    "mass": rng.standard_normal((robots, nb)),
    "placements": rng.standard_normal((robots, nb, 6)),   # 6D right-trivialized twist per body
    "gravity": rng.standard_normal((robots, 3)),
    "damping": rng.standard_normal((robots, nv)),
}
pt["mass"][:, 0] = 0.0   # body 0 is the massless universe root
_, da = batch.aba_jvp(ws, Q, V, TAU, dq, dv, dtau, param_tangents=pt)

a_bar = rng.standard_normal((robots, nv))
_, _, _, _, p_bars = batch.aba_vjp(
    ws, Q, V, TAU, a_bar, param_grads=["mass", "placements", "gravity", "damping"])
# Adjoint check: <a_bar, da> == sum_k <p_bars[k], pt[k]>
lhs = float(np.sum(a_bar * da))
rhs = sum(float(np.sum(p_bars[k] * pt[k])) for k in pt)
print(np.isclose(lhs, rhs))                               # True

# Dense RNEA inertial torque regressor Y (robots, nv, 10*nb) + optional parameter Jacobians
reg = batch.joint_torque_regressor(ws, Q, V, A_in, placements=True, gravity=True, damping=True)
Jg = batch.rnea_gravity_jacobian(ws, Q)                   # lightweight O(nb) standalone (robots, nv, 3)
print(np.allclose(reg["gravity"], Jg))                    # True
# --8<-- [end:param_diff]

# --8<-- [start:cuda]
cu = arti.cuda
if cu is not None and cu.is_available():
    import torch

    f64 = dict(dtype=torch.float64, device="cuda")
    device = cu.DeviceModel(model)
    cuda_batch = cu.Batch(device, model, batch_size=robots)

    # From host arrays: checked, derived values computed on the host, then copied to the GPU
    cuda_batch.upload_gravity(gravity)                                  # (robots, 3), NumPy

    # From CUDA tensors: no host transfer, no synchronization, no checks
    g = torch.tensor(gravity, **f64)                                    # e.g. drawn on the GPU
    cuda_batch.upload_gravity_cuda(g)                                   # (robots, 3)
    cuda_batch.upload_damping_cuda(torch.tensor(damping, **f64))        # (robots, nv)
    cuda_batch.upload_inertias_cuda(torch.tensor(mass * scale, **f64),  # (robots, nb)
                                    torch.tensor(np.repeat(com[None], robots, axis=0).reshape(robots, -1), **f64),   # (robots, nb * 3)
                                    torch.tensor((inertia_com * scale[:, :, None, None]).reshape(robots, -1), **f64))  # (robots, nb * 9)

    done = torch.tensor([2, 7, 11], dtype=torch.int32, device="cuda")  # a reset of some robots
    cuda_batch.upload_gravity_cuda(g[done.long()] * 1.05, robots=done)
# --8<-- [end:cuda]
if cu is not None and cu.is_available():
    g[done.long()] *= 1.05
    cuda_batch.upload(q=Q, v=V, tau=TAU)
    expected = model.with_inertias(inertias).with_gravity(g[3].cpu().numpy()).with_damping(damping[3])
    print(np.allclose(cu.aba(cuda_batch)[3], arti.aba(expected, Q[3], V[3], TAU[3])))   # True
    cuda_batch.clear_parameter_overrides()

# --8<-- [start:torch]
try:
    import torch
    import articulus.torch as at
except ImportError:
    torch = None
if torch is not None:
    arm = arti.load_urdf("assets/urdf/panda/panda.urdf", constrain_mimic_joints=True)   # nq == nv
    device = "cuda" if torch.cuda.is_available() and arti.cuda is not None else "cpu"
    f64 = dict(dtype=torch.float64, device=device)
    tws = at.make_workspace(arm, robots, device=device)            # a workspace of your own
    at.upload_gravity(tws, torch.tensor(gravity, **f64))           # CUDA tensors stay on the GPU
    q = torch.tensor(np.stack([arti.random_configuration(arm, seed=i) for i in range(robots)]), **f64)
    v = torch.zeros(robots, arm.nv, **f64)
    tau = torch.zeros(robots, arm.nv, **f64, requires_grad=True)
    a = at.aba(arm, q, v, tau, workspace=tws)                      # differentiable, per-robot gravity
    a.square().sum().backward()
    a3 = arti.aba(arm.with_gravity(gravity[3]), q[3].cpu().numpy(), np.zeros(arm.nv), np.zeros(arm.nv))
    print(np.allclose(a[3].detach().cpu().numpy(), a3))           # True
# --8<-- [end:torch]

# --8<-- [start:torch_diff]
if torch is not None:
    # Differentiable model parameters directly on PyTorch ops (shared across the batch or per robot)
    nb_arm = arm.num_bodies
    mass_t = torch.tensor([arm.inertia(b).mass for b in range(nb_arm)], **f64, requires_grad=True)
    offsets_t = torch.tensor(
        np.array([np.asarray(arm.placement(b))[:3, 3] for b in range(nb_arm)]),
        **f64, requires_grad=True)                                 # (nb, 3) 3D link offsets
    grav_t = torch.tensor([0.0, 0.0, -9.81], **f64, requires_grad=True)
    damp_t = torch.full((arm.nv,), 0.1, **f64, requires_grad=True)

    a_p = at.aba(arm, q, v, tau.detach(),
                 mass=mass_t, placements=offsets_t, gravity=grav_t, damping=damp_t)
    a_p.square().sum().backward()                                  # grads auto-summed across batch
    Y_t = at.joint_torque_regressor(arm, q, v, a_p.detach())       # (robots, nv, 10 * nb)
    print(mass_t.grad.shape, offsets_t.grad.shape, grav_t.grad.shape, tuple(Y_t.shape))
# --8<-- [end:torch_diff]
