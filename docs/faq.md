# FAQ

## Which backend should I use?

| Situation | Backend |
|---|---|
| One robot, a control loop, a solver that calls the dynamics one state at a time | the scalar CPU API (`articulus::rnea`, `arti.rnea`) |
| A few to a couple of thousand robots or states on the CPU | SIMD batches (`articulus::simd`, `articulus.batch`), with threads |
| GPU-resident workloads — from single-robot MPC ($B=1$, cooperative warp/block kernels) to thousands of robots | CUDA batches (`articulus::cuda`, `articulus.cuda`) |
| Training in PyTorch | `articulus.torch`, which picks SIMD or CUDA from the tensors' device |
| Training or optimization in JAX | `articulus.jax`, native XLA FFI custom calls lowering to CPU SIMD or CUDA |

From Python, one scalar call costs about half a microsecond on top of the algorithm; batches spread
their fixed cost over the robots and run at the C++ speed. The [benchmarks](benchmarks/index.md) show
where each backend wins for each algorithm and batch size.

## Which workspace does an algorithm need, and can I share one between threads?

Every algorithm takes a `Workspace`; dense derivatives also take a `DerivativeWorkspace`, JVPs a
`JvpWorkspace` and VJPs a `VjpWorkspace`. Share the model between threads freely, but give each thread
its own workspaces. [Workspaces](concepts/workspaces.md) has the full table and the reasons.

## How do I get the gradient of a loss through the dynamics?

With a VJP: pass $\partial L/\partial \boldsymbol{y}$ for the output, get $\partial L/\partial \boldsymbol{x}$ for every input.

=== "Python"

    ```python
    a = arti.aba(model, q, v, tau)
    _, dL_dtau, dL_dq, dL_dv = arti.aba_vjp(model, q, v, tau, dL_da)
    ```

=== "C++"

    ```cpp
    articulus::aba_vjp(model, workspace, vjp, q, v, tau, dL_da, a, dL_dtau, dL_dq, dL_dv);
    ```

In PyTorch, `at.aba(...)` and `loss.backward()` do the same; in JAX, `jax.grad` / `jax.vjp` through
`aj.aba(...)` lowers directly to the analytical VJP via XLA FFI. See [tutorial 6](tutorials/06-jvp-vjp.md)
and [VJPs](differentiation/index.md#vjp).

## When should I use a JVP or VJP instead of the dense derivatives?

Whenever you only need products with the derivative: a gradient (VJP), a directional sensitivity (JVP),
a Krylov or Newton-CG solve. A product costs about two to three times the algorithm; the dense matrix
costs about `nv` times. Build the matrix when you need it whole: a linearization for MPC, iLQR or DDP,
or a small model. See [Differentiation](differentiation/index.md).

## How do I use Articulus inside PyTorch or JAX training?

- **PyTorch:** `import articulus.torch as at`, then call `at.aba`, `at.rnea`, `at.step`,
  `at.frame_placement`, ... on `(batch, dims)` tensors. They are differentiable, run on CPU or CUDA
  tensors, and their backward pass is the analytical VJP. See [tutorial 9](tutorials/09-pytorch.md),
  [PyTorch](guides/pytorch.md), and [ML pipelines](guides/pytorch.md).
- **JAX:** `import articulus.jax as aj`, then call `aj.aba`, `aj.rnea`, `aj.step`, `aj.constrained_step`,
  ... inside `jax.jit`, `jax.vmap`, `jax.grad`, `jax.jacfwd`, and `jax.lax.scan`. Every op is a native
  XLA FFI custom call on CPU SIMD and CUDA. See [JAX](guides/jax.md) and
  [ML pipelines](guides/pytorch.md).

## How do I give every robot its own masses, gravity or friction?

On a batch, upload per-robot values; every dynamics algorithm and derivative then uses them:

=== "Python"

    ```python
    ws = at.make_workspace(model, batch_size)          # articulus.torch
    at.upload_gravity(ws, gravity)                     # (batch, 3)
    a = at.aba(model, q, v, tau, workspace=ws)
    ```

=== "C++"

    ```cpp
    batch.upload_inertias(inertias);   // inertias[robot * num_bodies + body]
    batch.upload_gravity(gravity);     // one vector per robot
    ```

Values shared by all robots go on the model instead (`model.with_gravity(...)`). See
[Per-robot parameters](guides/parameters.md).

## Can I change a model after loading it?

A model never changes once it is in use. Each `with_*` method returns a **new model** with the change:

| Method | Changes |
|---|---|
| `with_gravity(g)` | the gravity vector |
| `with_inertia(body, inertia)`, `with_inertias(inertias)` | one body's or every body's mass, center of mass and inertia |
| `with_placement(body, placement)`, `with_placements(placements)` | one body's or every body's parent-to-joint placement |
| `with_armature(values)` | rotor inertia per coordinate (`nv` values) |
| `with_damping(values)` | viscous damping per coordinate |
| `with_friction(values, velocity_scale)` | Coulomb friction per coordinate |
| `with_joint_info_dynamics(velocity_scale)` | applies the damping and friction stored in URDF `<dynamics>` or MJCF `<joint>` tags |

=== "Python"

    ```python
    heavier = model.with_gravity(np.array([0.0, 0.0, -11.0]))

    base = model.body_index("base")
    old = model.inertia(base)
    payload = arti.Inertia(old.mass + 2.0, old.com, old.inertia_com)   # 2 kg more on the base
    loaded = model.with_inertia(base, payload)

    a = arti.aba(loaded, q, v, tau)        # the original model is unchanged
    ```

=== "C++"

    ```cpp
    const auto heavier = model.with_gravity({ 0.0, 0.0, -11.0 });

    const int base = model.body_index("base");
    auto payload = model.inertia()[base];
    payload.mass += 2.0;                   // 2 kg more on the base
    const auto loaded = model.with_inertia(base, payload);

    articulus::Workspace<double> workspace(loaded); // a workspace belongs to one model
    ```

- **Workspaces and device models:** build new ones for the new model. In Python the default workspace
  comes with the model; if you add bodies or frames to a model still being built, its default workspace is
  reset and any existing user-created `Workspace` or `BatchWorkspace` raises `ValueError` on use.
- **Not changeable:** the topology, the joint types, and the frames. Build a new
  model for those ([tutorial 1](tutorials/01-models.md#build-a-model-in-code)).
- **Different values per robot of a batch:** upload them to the batch instead — including inertias,
  body placements, gravity, armature, damping, and friction ([per-robot parameters](guides/parameters.md)).

## How do I load a floating-base robot, and what is in `q`?

Pass `free_floating_base=True` (Python) or set `UrdfOptions::free_floating_base` /
`MjcfOptions::free_floating_base` (C++) when the URDF or MJCF has no floating joint of its own (MJCF
mobile robots usually declare `<freejoint/>` already, which is preserved automatically). The base's
coordinates come first: `q[0:4]` is a unit quaternion `(w, x, y, z)` and `q[4:7]` the position;
`v[0:3]` and `v[3:6]` are the base's angular and linear velocity, in the base frame. So `nq = nv + 1`.
See [tutorial 2](tutorials/02-configurations.md).

## Why do I get a wrong result when I add `v * dt` to `q`?

Because a quaternion is not a vector: `q + v * dt` leaves the unit sphere, and the base's velocity is in
the base frame, not in the coordinates of `q`. Use `integrate(model, q, v, dt)`, and
`difference(model, q0, q1)` for the error between two configurations. Every derivative "in `q`" uses the
same tangent directions, so it has `nv` columns.

## What are the first six entries of `tau` for a floating base?

The wrench on the base (angular, then linear), in the base frame: the force an invisible hand would
apply to produce the accelerations. A legged robot gets it from its contacts instead; see
[Contacts](guides/contacts.md) and [Constrained dynamics](guides/contacts.md#constrained-dynamics).

## In which frame are velocities and Jacobians expressed?

You choose, with `ReferenceFrame`: `LOCAL` (the frame's axes and origin), `LOCAL_WORLD_ALIGNED` (world
axes at the frame's origin; usually what you want for a foot or a hand) or `WORLD` (world axes and
origin). Spatial vectors are always angular first. See [Frames and conventions](concepts/frames.md).

## How do I add contacts or solve constrained dynamics?

Describe the contacts as a `ContactSet` (frames, each with a point force or a wrench). RNEA and ABA take
given contact forces; `constrained_aba` solves for the accelerations and the forces together, and
`impulse_dynamics` for an impact. All have JVPs, VJPs and dense derivatives. See
[Contacts](guides/contacts.md) and [Constrained dynamics](guides/contacts.md#constrained-dynamics). There is no
collision detection: you choose which contacts are active.

## My URDF or MJCF has mimic joints. What happens?

By default the loader rejects URDF `<mimic>` and linear MJCF `<equality><joint>` constraints, so that
nothing is silently wrong. `constrain_mimic_joints` enforces them (the mimic joint owns no coordinate;
every algorithm, ABA and the derivatives included, folds it into its source), and `allow_mimic_joints`
loads them as independent joints. See [Mimic joints](concepts/mimic.md).

## How do I keep data on the GPU between steps?

In Python, pass `download=False` and chain calls on the batch, or use the `*_cuda` functions, which take
and return CUDA tensors without touching the host. In C++, results stay on the device until you download
them. For loops of small calls, capture them once with a CUDA graph (`at.cuda_graph` in PyTorch), or run
inside `jax.jit` / `jax.lax.scan` with `articulus.jax` directly on XLA's CUDA stream. See
[CUDA batches](guides/cuda.md) and [JAX](guides/jax.md).

## Single or double precision?

Both, on every backend. The model decides which one runs (`model.to_float32()` in Python,
`model.cast<float>()` in C++).

- **`float`** is faster, most of all on consumer GPUs and in SIMD batches (twice the robots per register).
  It is usually enough for learning.
- **`double`** is the default. Prefer it for optimization, finite-difference checks, long rollouts and
  badly conditioned problems, such as constrained dynamics with nearly redundant contacts.

See [Single and double precision](guides/backends.md#precision).

## How do I check that my URDF or MJCF loaded correctly?

Print the model (`print(model)`, `model.body_names`, `model.joint_kinds`, `model.frame_names`,
`arti.total_mass(model)`) and verify `aba(model, q, v, rnea(model, q, v, a)) == a` to check the bodies,
coordinates, frames, and inertias. For URDF models, you can also inspect the geometry visually with
`python examples/python/09_multi_robot_viewer.py --viewer` (or the viewer snippet in
[tutorial 11](tutorials/13-viewer.md)), with `--collision` showing collision geometry.

## ABA returns NaN or throws. Why?

ABA needs every joint's articulated inertia to be positive: a massless body at the end of a chain, or a
NaN in the state, makes it singular. With runtime validation on, the single-robot functions throw
`std::domain_error` and batches mark only the failed robot's output as NaN; without it, the result is
NaN. See [Errors and invalid input](guides/errors.md#aba-positive-definiteness).

## Can I use Articulus from C++ only, or from Python only?

Yes. The C++ core is header-only with no dependency; the Python package needs only NumPy (plus optional
PyTorch for `articulus.torch` or JAX for `articulus.jax`). See [Installation](getting-started/installation.md).

## Is it thread-safe?

Models are read-only and can be shared. Workspaces and batches are not: one per thread. Python batch and
CUDA calls release the GIL while they run, and each batch has a lock, so sharing one between threads is
serialized rather than unsafe. SIMD batches have their own worker threads (`threads=`), and their thread
pool is fork-safe: a workspace inherited across `fork()` starts fresh worker threads in the child on its
first threaded call.

## What does Articulus not do (yet)?

- **No collision detection or contact search.** Contacts and constrained dynamics take a contact set that
  you choose.
- **Joint limits are not enforced.** They are stored, and only `is_configuration_valid` and
  `random_configuration` use them. No algorithm enforces position, velocity or effort limits.
- **No general closed kinematic loops.** Only trees (from URDF, MJCF, or built in code), plus affine mimic joints; general nonlinear loops can be enforced as bilateral equality constraints.
- **No user-defined joint types.**
- **Per-robot parameters keep the tree topology fixed.** They cover inertias, link placements (6D poses or
  3D offsets), gravity, armature, damping and friction (all differentiable), but not joint axes or tree
  topology.
- **No second-order derivatives.**
- **AVX2 is the only SIMD instruction set.** There are no NEON or AVX-512 backends.

Unilateral frictional contact, general closed loops, second-order derivatives and the NEON/AVX-512 backends are planned.

## How does it compare with Pinocchio, GRiD, frax and Bard?

The [benchmark report](benchmarks/index.md) measures every algorithm against Pinocchio on one robot and
on threads, and against GRiD, frax and Bard on batches, algorithm by algorithm and on whole problems
([individual algorithms](benchmarks/algorithms.md) and [whole problems](benchmarks/problems.md)). The
[README](https://github.com/upatras-lar/articulus#feature-comparison) compares their features.
