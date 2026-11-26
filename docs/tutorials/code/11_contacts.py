# Tutorial 11: contacts and constrained dynamics. Run from the repository root.
# --8<-- [start:setup]
import numpy as np
import articulus as arti
import articulus.batch as batch

model = arti.load_urdf("assets/urdf/go2/go2.urdf", free_floating_base=True)
nv = model.nv
q = arti.neutral(model)
rng = np.random.default_rng(0)
v = 0.1 * rng.standard_normal(nv)
tau = np.zeros(nv)
M, h = arti.crba(model, q), arti.nonlinear_effects(model, q, v)
# --8<-- [end:setup]

# --8<-- [start:set]
K, R = arti.ContactKind, arti.ReferenceFrame
feet = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
contacts = arti.ContactSet(model, [(foot, K.POINT) for foot in feet])   # LOCAL_WORLD_ALIGNED by default
print(contacts.force_dimension)                 # 12: a 3D force per foot, in world axes
Jc = arti.contact_jacobian(model, contacts, q)  # (12, nv): the feet's linear velocities are Jc v
# --8<-- [end:set]

# --8<-- [start:given]
# Forces you give enter the dynamics like external forces: M a + h = tau + Jc^T lambda
lam = np.tile([0.0, 0.0, 40.0], 4)              # 40 N up on each foot
a = arti.aba(model, q, v, tau, contacts=contacts, contact_forces=lam)
print(np.allclose(M @ a + h, tau + Jc.T @ lam))                                        # True
print(np.allclose(arti.rnea(model, q, v, a, contacts=contacts, contact_forces=lam), tau))   # True
# --8<-- [end:given]

# --8<-- [start:constrained]
# Forces Articulus solves for, so that the feet do not accelerate
a, lam, result = arti.constrained_aba(model, contacts, q, v, tau)
print(result.residual < 1e-8)                                       # True: converged
print(np.allclose(arti.contact_acceleration(model, contacts, q, v, a), 0.0, atol=1e-8))   # True
print(np.allclose(M @ a + h, tau + Jc.T @ lam))                     # True: the same equation
print(lam.reshape(4, 3)[:, 2])               # vertical forces: small, since with tau = 0 the legs fold
# --8<-- [end:constrained]

# --8<-- [start:derivatives]
a_bar = rng.standard_normal(nv)                 # a cotangent on a
_, _, q_bar, v_bar, tau_bar, _ = arti.constrained_aba_vjp(model, contacts, q, v, tau, a_bar)
eps = 1e-6
dtau = rng.standard_normal(nv)
a_moved, _, _ = arti.constrained_aba(model, contacts, q, v, tau + eps * dtau)
print(np.isclose(a_bar @ (a_moved - a) / eps, tau_bar @ dtau, rtol=1e-4))   # True
# --8<-- [end:derivatives]

# --8<-- [start:simd]
robots = 256
ws = batch.BatchWorkspace(model, batch_size=robots, threads=0)
Q = np.stack([arti.neutral(model)] * robots)
V = 0.1 * rng.standard_normal((robots, nv))
TAU = rng.standard_normal((robots, nv))
A, LAM, result = batch.constrained_aba(ws, contacts, Q, V, TAU)    # one contact set for the batch
print(A.shape, LAM.shape, result.residual < 1e-8)                 # (256, 18) (256, 12) True
LAM_given = rng.standard_normal((robots, contacts.force_dimension))
A_given = batch.aba(ws, Q, V, TAU, contacts=contacts, contact_forces=LAM_given)   # given forces too
print(np.allclose(A[5], arti.constrained_aba(model, contacts, Q[5], V[5], TAU[5])[0]))   # True
# --8<-- [end:simd]

# --8<-- [start:cuda]
cu = arti.cuda
if cu is not None and cu.is_available():
    import torch

    f64 = dict(dtype=torch.float64, device="cuda")
    device = cu.DeviceModel(model)
    cuda_batch = cu.Batch(device, model, batch_size=robots)
    cuda_batch.upload_contacts(contacts)                    # the set is batch state on the GPU
    cuda_batch.upload_cuda(q=torch.tensor(Q, **f64), v=torch.tensor(V, **f64), tau=torch.tensor(TAU, **f64))
    A_gpu, LAM_gpu = cu.constrained_aba_cuda(cuda_batch)    # (robots, nv) and (robots, 12) CUDA tensors
    print(np.allclose(A_gpu.cpu().numpy(), A))              # True

    cuda_batch.upload_contact_forces(LAM_given)             # given forces: rnea and aba include them
    cuda_batch.upload(q=Q, v=V, tau=TAU)
    print(np.allclose(cu.aba(cuda_batch), A_given))         # True
# --8<-- [end:cuda]

# --8<-- [start:cuda_bind]
if cu is not None and cu.is_available():
    # No copies: bind the state and the given forces, and write the outputs into tensors of yours
    q, v, tau = torch.tensor(Q, **f64), torch.tensor(V, **f64), torch.tensor(TAU, **f64)
    forces = torch.tensor(LAM_given, **f64)                 # e.g. computed on the GPU by your code
    cuda_batch.bind(q=q, v=v, tau=tau, contact_forces=forces)  # needs the contact set uploaded first
    a = torch.empty(robots, nv, **f64)
    lam = torch.empty(robots, contacts.force_dimension, **f64)
    cu.constrained_aba_cuda(cuda_batch, out=(a, lam))       # reads q, v, tau in place
    print(np.allclose(a.cpu().numpy(), A))                  # True

    cuda_batch.bind(a=a)                                    # aba's output, too
    forces.mul_(2.0)                                        # new forces, written in place
    cu.aba_cuda(cuda_batch)                                 # reads them, writes a
    print(np.allclose(a.cpu().numpy(), batch.aba(ws, Q, V, TAU, contacts=contacts, contact_forces=2 * LAM_given)))
    cuda_batch.unbind()
    cuda_batch.clear_contacts()                             # also unbinds the contact arrays
# --8<-- [end:cuda_bind]
