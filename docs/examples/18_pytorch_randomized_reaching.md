# 18. PyTorch: randomized reaching

[:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/18_pytorch_randomized_reaching.py){ .md-button }

Python only: there is no C++ port, since PyTorch is a Python library. Optional, like example 15: it prints a message and
exits 0 if PyTorch is not installed. It runs on the GPU when one is available; `--device cpu` forces the CPU.

## The big picture

Domain randomization and backpropagation through time meet here. A batch of Pandas, each with its own masses, gravity,
armature, damping and friction, learns open-loop torques that bring the end effector to a target at rest. Every gradient
comes from closed-form VJPs of the dynamics and kinematics; nothing is traced through the recursions.

## Walkthrough

**A workspace of its own.** Per-robot parameters live in a workspace you make and pass to each call. The uploads take the
batch first, and accept tensors or NumPy arrays:

```python
workspace = at.make_workspace(model, count, device=device)
at.upload_inertias(workspace, mass, com, inertia_com)
at.upload_gravity(workspace, gravity)
at.upload_armature(workspace, armature)
at.upload_damping(workspace, damping)
at.upload_friction(workspace, friction, velocity_scale)
```

**The rollout.** Semi-implicit Euler under gravity compensation plus the learned torques, then a loss on the frame:

```python
gravity = at.rnea(model, q, zero, zero, workspace=workspace)
v = v + dt * at.aba(model, q, v, gravity + step_torque, workspace=workspace)
q = q + dt * v
...
_, position = at.frame_placement(model, q, frame, workspace=workspace)
twist = at.frame_velocity(model, q, v, frame, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, workspace=workspace)
```

`loss.backward()` then runs the analytical VJP of every step. The example first compares that gradient with a finite
difference of the whole rollout, at random torques where the gradient is not close to zero.

**Reset some robots, after `backward`.** A workspace holds only the current parameters, so a graph built before an upload
cannot be differentiated afterwards, and `backward` raises an error rather than returning wrong gradients. In this kind
of loop, a robot that finishes early gets its new parameters with the next rollout:

```python
randomize(workspace, model, len(finished), rng, robots=finished)
```

**The same values for all robots** belong on the model, with no per-robot memory and no workspace of your own:

```python
shared = model.with_armature(armature).with_damping(damping).with_friction(friction, 0.2)
```

**Forward mode.** `torch.autograd.forward_ad` reaches the closed-form JVPs, and the example checks them against the VJP.

**A floating base.** A Go2's foot pose and center of mass go through `at.Configuration`, with a loss built from
`at.log6`, on the same device as the rest of the example.

## What the checks mean

| Check | Why it matters |
|---|---|
| The rollout's gradient matches a finite difference | The VJPs compose correctly over the whole rollout, with every parameter in play |
| Training reduces the loss | The gradients are useful, not just correct |
| `backward` after an upload raises an error | A stale graph cannot return wrong gradients |
| RNEA inverts ABA with the model's values | Armature, damping and friction agree between the two |
| The JVP and the VJP agree | Forward and reverse mode are adjoints |
| A foot's pose and the center of mass differentiate | `at.Configuration` works with the new operations |

## Options

`--seed`, `--batch`, `--rollout-steps`, `--dt`, `--epochs`, `--lr`, `--device auto|cpu|cuda`.

## Try it

- `--batch 2048 --device cpu`, then the same on the GPU, to compare backends at your scale.
- Remove `randomize` and put the values on the model, to see the cost of per-robot parameters.
