# Tutorial 10: differentiable dynamics in JAX. Run from the repository root.
# --8<-- [start:aba]
import jax
import jax.numpy as jnp
import numpy as np
import articulus as arti
import articulus.jax as aj

jax.config.update("jax_enable_x64", True)

model = arti.load_urdf("assets/urdf/panda/panda.urdf", constrain_mimic_joints=True)  # fixed base, nq == nv
robots, nv = 64, model.nv

q = jnp.asarray(np.stack([arti.random_configuration(model, seed=i) for i in range(robots)]))
v = jnp.zeros((robots, nv))
tau = jnp.zeros((robots, nv))

@jax.jit
def loss_fn(q, v, tau):
    a = aj.aba(model, q, v, tau)      # (robots, nv), native XLA FFI on CPU SIMD or CUDA
    return jnp.sum(a ** 2)

dq, dtau = jax.jit(jax.grad(loss_fn, argnums=(0, 2)))(q, v, tau)
print(dq.shape, dtau.shape)
# --8<-- [end:aba]

# --8<-- [start:rollout]
# Learn the constant torques that bring every arm to its target in 0.5 s, by backpropagating
# through 50 steps of semi-implicit Euler fused inside jax.lax.scan.
q0 = q                                # each arm starts somewhere else
target = q0 + 0.2                     # and moves every joint by 0.2
dt = 0.01

def rollout_loss(tau):
    def body(carry, _):
        q_cur, v_cur = carry
        q_next, v_next = aj.step(model, q_cur, v_cur, tau, dt)
        return (q_next, v_next), None

    (q_final, _), _ = jax.lax.scan(body, (q0, jnp.zeros((robots, nv))), None, length=50)
    return jnp.mean(jnp.sum((q_final - target) ** 2, axis=1))

val_and_grad = jax.jit(jax.value_and_grad(rollout_loss))

tau = jnp.zeros((robots, nv))
m = jnp.zeros_like(tau)
v_opt = jnp.zeros_like(tau)
lr, b1, b2, eps = 2.0, 0.9, 0.999, 1e-8
for step in range(1, 201):
    loss, g = val_and_grad(tau)
    m = b1 * m + (1.0 - b1) * g
    v_opt = b2 * v_opt + (1.0 - b2) * (g * g)
    m_hat = m / (1.0 - b1 ** step)
    v_hat = v_opt / (1.0 - b2 ** step)
    tau = tau - lr * m_hat / (jnp.sqrt(v_hat) + eps)

print(f"loss after training: {float(loss):.2e}")
# --8<-- [end:rollout]

# --8<-- [start:vmap_dr]
# Domain randomization via jax.vmap over per-robot masses and gravity, plus multi-tangent jacfwd:
base_masses = jnp.asarray([model.inertia(i).mass for i in range(model.num_bodies)])
rng = np.random.default_rng(0)
mass_batch = base_masses[None, :] * jnp.asarray(rng.uniform(0.9, 1.1, size=(robots, model.num_bodies)))
grav_batch = jnp.broadcast_to(jnp.array([0.0, 0.0, -9.81]), (robots, 3))

step_dr = jax.jit(
    jax.vmap(lambda q_i, v_i, tau_i, m_i, g_i: aj.step(model, q_i, v_i, tau_i, dt, mass=m_i, gravity=g_i))
)
q_dr, v_dr = step_dr(q0, jnp.zeros((robots, nv)), tau, mass_batch, grav_batch)

# Multi-tangent jacfwd computes da/dtau (= M(q)^-1) for one robot in a single FFI call:
da_dtau = jax.jit(jax.jacfwd(lambda tau_i: aj.aba(model, q0[0], jnp.zeros(nv), tau_i)))(tau[0])
print("vmap_dr:", q_dr.shape, "jacfwd:", da_dtau.shape)
# --8<-- [end:vmap_dr]

# --8<-- [start:gpu]
# The exact same jitted function runs on CUDA when a JAX GPU device is present:
gpus = [d for d in jax.devices() if d.platform == "gpu"]
if gpus:
    gpu = gpus[0]
    q_gpu = jax.device_put(q0, gpu)
    tau_gpu = jax.device_put(jnp.zeros((robots, nv)), gpu)
    dq_gpu, dtau_gpu = jax.jit(jax.grad(loss_fn, argnums=(0, 2)))(
        q_gpu, jax.device_put(jnp.zeros((robots, nv)), gpu), tau_gpu
    )
    print("gpu:", dq_gpu.devices(), dtau_gpu.shape)
# --8<-- [end:gpu]
