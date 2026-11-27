# 5. Store a robot

**Build:** a data structure that all our dynamics algorithms can read.

For each link, we need to know its parent, where its joint is, and how its mass is distributed.
We will use one revolute hinge per link. Each hinge rotates about its local z axis.

## Number parents before their children

Our two-link arm uses indices 0 and 1:

```text
fixed world
    |
  link 0
    |
  link 1
```

Its parent list is `[-1, 0]`. The value `-1` means the fixed world. This convention belongs to this
small implementation; the production Articulus model has an explicit universe body.

A branching model could use `[-1, 0, 0]`: links 1 and 2 both attach to link 0. The requirement is that
every parent occurs before its children. Then a loop from first to last visits parents first,
and a reversed loop visits children first. We will use these two orders repeatedly.

## Decide what is fixed and what changes

| Quantity | Stored per link | Changes as the robot moves? |
|---|---|---|
| Parent index | One integer | No |
| Joint placement rotation | Three-by-three matrix | No |
| Joint placement translation | Three-vector | No |
| Spatial inertia | Six-by-six matrix | No, when expressed in the link's own frame |
| Joint angle `q[i]` | One number | Yes |
| Joint speed `speed[i]` | One number | Yes |
| Joint acceleration | One number | Yes |

The joint placement describes the child frame when its angle is zero. The current pose from child
to parent is a rotation $\boldsymbol{R}_{\mathrm{fixed}}\boldsymbol{R}_z(q_i)$ and translation $\boldsymbol{r}_{\mathrm{fixed}}$.
We rotate about the child's hinge after applying the fixed placement.

The body's own rotation direction is the six-vector

$$
\boldsymbol{\mathcal{S}}=[0,0,1,0,0,0]^{\mathsf T}.
$$

It is called a **motion subspace**: `S * speed[i]` turns a one-number hinge speed into the body's
allowed six-component joint motion. The dot product `S @ force` extracts the wrench's z torque.
A joint that slides instead of rotating would need a different $\boldsymbol{\mathcal{S}}$ and a different joint transform.

## Create the two-link model

```python
--8<-- "docs/mathematics/code/robot.py:model"
```

`@dataclass` supplies a constructor for the four listed fields, so we can create a `Model` by
passing those four lists. Both links are uniform one-kilogram, one-metre rods, with local x pointing along the rod. Their
centers are `[0.5, 0, 0]`. The second hinge is one metre along its parent's x axis. Its placement
translation is therefore `[1, 0, 0]`; its rotation at zero angle is the identity.

The function `transforms` inverts each child-to-parent pose and returns the adjoint matrices
$\operatorname{Ad}_{\boldsymbol{T}_i}$ from [lesson 4](spatial.md), with $\boldsymbol{T}_i=\boldsymbol{T}_{i\leftarrow\pi(i)}$.
We write $\pi(i)$ for the parent index, so a position and a parent never share a symbol. `zip` takes one rotation, translation, and angle at a time.

## Keep joint values separate from body vectors

For this robot, `speed` has shape `(2,)`. Body velocities will have shape `(2, 6)`.
These arrays answer different questions: the first stores the two hinge rates; the second stores
the full motion of each link, including motion inherited from its parent.

Likewise, a joint acceleration is one scalar, while a body acceleration has six components.
Keeping those names and shapes distinct prevents many implementation mistakes.

```sh
python3 docs/mathematics/code/check_lessons.py model
```

## Try it

Add a third rod attached to link 0, at translation `[0, 1, 0]`. What parent list should you use?
Do you need to change the order in which the algorithms walk the model?

??? success "Check your answer"

    Use `[-1, 0, 0]`, three placement rotations, three translations, and three independent inertia
    entries. The same forward and reversed loops work. Give the state arrays three entries too.
    A branch changes the model data, not the traversal algorithm.

!!! tip "In Articulus"
    `Model<T>` stores the kinematic tree (with an explicit universe body 0, multi-DoF and manifold joints, fixed frames, and mimic joints) once, separated from mutable evaluation scratch in `Workspace<T>`. See [Models and URDF](../guides/models.md) and the [C++ model API](../reference/cpp/articulus/model.md).

[Next: calculate the torque needed at every hinge →](rnea.md)
