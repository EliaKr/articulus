# Mimic joints

A mimic joint copies another joint's motion: the two fingers of a parallel gripper, a robot hand's coupled
phalanges, a geared linkage. Articulus treats it as what it is, one degree of freedom, in every algorithm.

$$
q_m = \kappa\,q_s + \beta, \qquad \dot{q}_m = \kappa\,\dot{q}_s, \qquad \ddot{q}_m = \kappa\,\ddot{q}_s
$$

$q_s$ is the **source** (leader) joint, $\kappa$ the multiplier and $\beta$ the offset.

## Loading a robot with mimic joints

=== "Python"

    ```python
    enforced = arti.load_urdf("panda.urdf", constrain_mimic_joints=True)
    print(enforced.nq, enforced.mimic_joints())   # 8 [(9, 8, 1.0, 0.0)]: body 9 copies body 8

    independent = arti.load_urdf("panda.urdf", allow_mimic_joints=True)
    print(independent.nq)                         # 9: the second finger is a joint of its own
    ```

=== "C++"

    ```cpp
    articulus::urdf::UrdfOptions options;
    options.constrain_mimic_joints = true;
    const auto enforced = articulus::urdf::load_file("panda.urdf", options);  // nq() == 8

    std::vector<double> q_mimic(enforced.mimic_joints().size());
    articulus::mimic_positions(enforced, q.data(), q_mimic.data()); // the implied q_m of every mimic joint
    ```

| Option | The mimic joint | Use it for |
|---|---|---|
| neither (default) | the URDF is rejected | nothing goes silently wrong |
| `constrain_mimic_joints` | owns no coordinate; every algorithm enforces the relation | the robot as it really moves |
| `allow_mimic_joints` | an ordinary independent joint; the relation is ignored | comparing with tools that ignore mimic tags |

- **No coordinates:** with the relation enforced, `nq`, `nv` and the layout of `q`, `v`, `a`, `tau` hold
  only the independent coordinates.
- **Chains are resolved:** a mimic of a mimic copies the underlying independent joint (multipliers multiply,
  offsets compose).
- **In code:** `add_mimic_body(name, parent, joint, placement, source_body, multiplier, offset, inertia)`.
  The source must be added first, and must be a one-coordinate joint.
- **The implied positions, velocities and accelerations** of the mimic joints come from
  `mimic_positions`, `mimic_velocities` and `mimic_accelerations` (C++, `algorithm/mimic.hpp`).

## The reduced coordinates

Write the full tree's coordinates (every joint, mimic joints included) in terms of the independent ones $\boldsymbol{y}$:

$$
\boldsymbol{q}_{\text{tree}} = \boldsymbol{G}\,\boldsymbol{y} + \boldsymbol{b}
$$

$\boldsymbol{G}$ is the identity, with a $\kappa$ in each mimic joint's row at its source's column. For the Panda's
gripper, with $\boldsymbol{y} = (q_1, \dots, q_7, q_{\text{left}})$:

$$
\begin{pmatrix} q_1 \\ \vdots \\ q_7 \\ q_{\text{left}} \\ q_{\text{right}} \end{pmatrix}
= \begin{pmatrix} \boldsymbol{I}_7 & 0 \\ 0 & 1 \\ 0 & 1 \end{pmatrix}
\begin{pmatrix} q_1 \\ \vdots \\ q_7 \\ q_{\text{left}} \end{pmatrix}
$$

Every algorithm is the tree's algorithm **projected onto $\boldsymbol{y}$**. Articulus never forms $\boldsymbol{G}$: each algorithm
applies it in its own way.

| Algorithm | How it handles mimic joints | Equals |
|---|---|---|
| kinematics, velocities, accelerations | evaluates the mimic body at $\kappa q_s + \beta$, $\kappa\dot{q}_s$, $\kappa\ddot{q}_s$ | the tree's, at the implied state |
| Jacobians, COM Jacobian, their time derivatives | adds the mimic's column, times $\kappa$, to its source's column | $\boldsymbol{J}_{\text{tree}}\,\boldsymbol{G}$ |
| RNEA | adds the mimic's torque, times $\kappa$, to its source's, in the same backward pass | $\boldsymbol{G}^{\mathsf T}\,\mathrm{RNEA}_{\text{tree}}(\boldsymbol{G}\boldsymbol{y} + \boldsymbol{b}, \boldsymbol{G}\dot{\boldsymbol{y}}, \boldsymbol{G}\ddot{\boldsymbol{y}})$ |
| CRBA, dense derivatives | runs on the tree, then adds each entry onto the independent coordinates | $\boldsymbol{G}^{\mathsf T} \boldsymbol{M}_{\text{tree}}\, \boldsymbol{G}$ |
| ABA, inverse mass matrix | a cluster recursion (below) | $(\boldsymbol{G}^{\mathsf T} \boldsymbol{M}_{\text{tree}} \boldsymbol{G})^{-1}(\dots)$ |

## ABA: clusters

ABA cannot just fold a mimic joint into its source: it eliminates one joint at a time, from the leaves up,
and a mimic joint is not independent of its source. Articulus uses **clustered dynamics / constraint
embedding** (Chignoli, Adrian, Kim, and Wensing, 2024, *"A Propagation Perspective on Recursive Forward
Dynamics for Systems with Kinematic Loops"*, [arXiv:2311.13732](https://arxiv.org/abs/2311.13732),
specialized to mimic joints):

- **A cluster** is a source joint and its mimic joints. Its acceleration, $\boldsymbol{y} = \ddot{q}_s$, is one unknown
  shared by all of them.
- **The open variable.** $\boldsymbol{y}$ is not eliminated at the source's body, as an ordinary coordinate would be.
  Every body on the paths from the cluster's bodies up to their **lowest common ancestor** $L$ carries $\boldsymbol{y}$
  along, as extra columns of its articulated-body quantities.
- **At $L$**, every body that moves with $\boldsymbol{y}$ has contributed, so $\boldsymbol{y}$ is eliminated there like an ordinary
  coordinate.
- **Bodies off those paths** run the plain ABA code.

```mermaid
flowchart TB
    root(["root"]) --> L["L: lowest common ancestor<br/>y eliminated here"]
    root --> other["other bodies<br/>plain ABA"]
    L --> s["source joint s<br/>adds its column, y = q̈_s"]
    L --> m1["mimic m1<br/>adds its column κ₁ s₁"]
    s --> m2["mimic m2<br/>adds its column κ₂ s₂"]
    classDef carries fill:#fde7d9,stroke:#c2410c,stroke-width:2px,color:#7c2d12
    classDef plain fill:transparent,stroke:#9ca3af,stroke-dasharray:4 3,color:#6b7280
    class L,s,m1,m2 carries
    class root,other plain
```

The orange bodies carry $\boldsymbol{y}$; the dashed ones run plain ABA. The two passes:

1. **Backward pass (leaves to root).** Each body on a cluster's path:
    - adds its own column $\boldsymbol{\mathcal{C}} = \kappa\,\boldsymbol{\mathcal{S}}$ (its joint's motion times its multiplier) to the open variable's
      terms;
    - eliminates its regular coordinates, as plain ABA does, with the open variable as an extra border;
    - passes the open variable's terms on to its parent.
2. **At $L$:** solves for $\boldsymbol{y}$, a small dense solve of the size of the open variables.
3. **Forward pass (root to leaves).** Recovers each body's acceleration as plain ABA does, and the mimic
   joints' accelerations as $\kappa_i\,\boldsymbol{y}$.

??? note "The equations"

    With $\boldsymbol{\mathcal{A}}$ the acceleration before a body's own joint acts, each body on a cluster's path satisfies, in its
    own frame,

    $$
    \boldsymbol{\mathcal{F}} = \boldsymbol{\mathcal{I}}^A \boldsymbol{\mathcal{A}} + \boldsymbol{\mathcal{B}}^A + \boldsymbol{\mathcal{U}}_y\,\boldsymbol{y}, \qquad \boldsymbol{\mathcal{U}}_y^{\mathsf T}\boldsymbol{\mathcal{A}} + \boldsymbol{D}_y\,\boldsymbol{y} = \boldsymbol{e}
    $$

    where $\boldsymbol{\mathcal{F}}$ is the spatial force from the parent, and the second relation collects the equations of $\boldsymbol{y}$,
    $\sum_b \boldsymbol{\mathcal{C}}_b^{\mathsf T} \boldsymbol{\mathcal{F}}_b = \boldsymbol{\tau}_y$, with $\boldsymbol{\mathcal{C}}_b = \kappa_b \boldsymbol{\mathcal{S}}_b$ the column body $b$ contributes.

    - **A body's own column:** $\boldsymbol{\mathcal{U}}_y \mathrel{+}= \boldsymbol{\mathcal{I}}^A \boldsymbol{\mathcal{C}}$, $\boldsymbol{D}_y \mathrel{+}= \boldsymbol{\mathcal{C}}^{\mathsf T}\boldsymbol{\mathcal{U}}_y^{\text{children}} +
      \boldsymbol{\mathcal{U}}_y^{\text{children}\,\mathsf T}\boldsymbol{\mathcal{C}} + \boldsymbol{\mathcal{C}}^{\mathsf T}\boldsymbol{\mathcal{I}}^A \boldsymbol{\mathcal{C}}$, $\boldsymbol{e} \mathrel{+}= \boldsymbol{\tau}_y - \boldsymbol{\mathcal{C}}^{\mathsf T}\boldsymbol{\mathcal{B}}^A$.
    - **Eliminating a regular coordinate** with the bordered system $\boldsymbol{D}\ddot{\boldsymbol{q}} = \boldsymbol{u} - \boldsymbol{\mathcal{U}}^{\mathsf T}\boldsymbol{\mathcal{A}} -
      \boldsymbol{\mathcal{S}}^{\mathsf T}\boldsymbol{\mathcal{U}}_y\,\boldsymbol{y}$: $\boldsymbol{\mathcal{U}}_y \mathrel{-}= \boldsymbol{\mathcal{U}} \boldsymbol{D}^{-1} \boldsymbol{\mathcal{S}}^{\mathsf T} \boldsymbol{\mathcal{U}}_y$, $\boldsymbol{D}_y \mathrel{-}= \boldsymbol{\mathcal{U}}_y^{\mathsf T} \boldsymbol{\mathcal{S}} \boldsymbol{D}^{-1}
      \boldsymbol{\mathcal{S}}^{\mathsf T} \boldsymbol{\mathcal{U}}_y$, $\boldsymbol{e} \mathrel{-}= \boldsymbol{\mathcal{U}}_y^{\mathsf T} \boldsymbol{\mathcal{S}} \boldsymbol{D}^{-1} \boldsymbol{u}$.
    - **At $L$:** $\boldsymbol{y} = \boldsymbol{D}_y^{-1}(\boldsymbol{e} - \boldsymbol{\mathcal{U}}_y^{\mathsf T}\boldsymbol{\mathcal{A}})$.

## The inverse mass matrix

The same recursion with one right-hand side per independent coordinate (a unit force on it), position only
and in the world frame like the plain one:

- **Pass 2 (leaves to root)** carries, for every column of a body's subtree, the bias force and the
  right-hand side of each open variable. A body adds its own open column, eliminates its regular
  coordinate, and eliminates the variables whose lowest common ancestor it is.
- **Pass 3 (root to leaves)** recovers the eliminated variables, then the regular coordinates, and adds
  $\boldsymbol{\mathcal{C}}\,\boldsymbol{y}$ to the motion of the bodies that carry an open column. The source's row of $\boldsymbol{M}^{-1}$ is $\boldsymbol{y}$.

??? note "The equations"

    Pass 2: $\boldsymbol{e}_j \mathrel{+}= \delta_j - \boldsymbol{\mathcal{C}}^{\mathsf T}\boldsymbol{\mathcal{P}}_j$ for a body's own open column; $\boldsymbol{D}^{-1}\boldsymbol{u}$ with
    $\boldsymbol{u} = \delta - \boldsymbol{\mathcal{S}}^{\mathsf T}\boldsymbol{\mathcal{P}}$ and $\boldsymbol{e}_j \mathrel{-}= \boldsymbol{W}^{\mathsf T}\boldsymbol{D}^{-1}\boldsymbol{u}$ for its regular coordinate; and for
    the variables $E$ it eliminates, $\boldsymbol{z} = \boldsymbol{D}_{EE}^{-1}\boldsymbol{e}_E$, $\boldsymbol{\mathcal{P}}_j \mathrel{+}= \boldsymbol{\mathcal{U}}_E \boldsymbol{z}$, $\boldsymbol{e}_O \mathrel{-}= \boldsymbol{D}_{OE}\boldsymbol{z}$.

    Pass 3: $\boldsymbol{y}_E = \boldsymbol{z} - \boldsymbol{D}_{EE}^{-1}(\boldsymbol{\mathcal{U}}_E^{\mathsf T}\boldsymbol{\mathcal{A}} + \boldsymbol{D}_{EO}\boldsymbol{y}_O)$, then $\boldsymbol{D}^{-1}(\boldsymbol{\mathcal{U}}^{\mathsf T}\boldsymbol{\mathcal{A}} + \boldsymbol{W}\boldsymbol{y})$ is
    subtracted from the regular coordinates.

## CRBA and the derivatives

There is no elimination to embed, so these use the projection directly:

- **The tree layout:** the plain algorithm runs on the tree with every mimic joint promoted to a coordinate
  (`Model::tree_nv()`).
- **The projection:** each entry is added onto the independent coordinates,
  $\boldsymbol{M}_r[\pi(i)][\pi(j)] \mathrel{+}= w_i w_j \boldsymbol{M}[i][j]$, with $\pi$ the tree-to-public map and $w = \kappa$ for
  mimic coordinates (else 1). No $\boldsymbol{G}$ and no dense tree-sized matrix is formed.
- **`aba_derivatives`** combines the cluster ABA, the cluster $\boldsymbol{M}^{-1}$ and the projected RNEA derivatives:
  $\partial \boldsymbol{a}/\partial \boldsymbol{x} = -\boldsymbol{M}_r^{-1}\,\partial\boldsymbol{\tau}_r/\partial \boldsymbol{x}$ (Carpentier and Mansard, RSS 2018, on the
  reduced dynamics).

## Cost

- **ABA:** a plain ABA plus a small dense block per open variable on the paths. About 1.2 times plain ABA
  for Talos's 12 mimic joints.
- **Inverse mass matrix:** the same as the plain one. Talos: 9.6 µs with its 12 mimic joints, 10.9 µs for
  the model with 12 independent joints instead.
- **No allocation:** the workspace holds the scratch of both recursions.
- **Models without mimic joints** pay nothing: the mimic branches are compiled out (C++ templates), and on
  CUDA each kernel picks the mimic-free instantiation once per launch.

## Backends

- **Every algorithm** handles mimic joints on the scalar CPU, SIMD and CUDA backends, with the same public
  layout.
- **ABA's checks** apply to each cluster's reduced block: a singular one is reported like a singular joint
  ([Errors](../guides/errors.md#aba-positive-definiteness)).
- **SIMD and CUDA** run CRBA and the derivatives on a nested workspace or batch of the tree layout
  (`Model::independent_copy()` builds it), and project the result back.
