# Mimic joints

A mimic joint copies another joint's motion: the two fingers of a parallel gripper, a robot hand's coupled
phalanges, a geared linkage. Articulus treats it as what it is, one degree of freedom, in every algorithm.

$$
q_m = \kappa\,q_s + \beta, \qquad \dot q_m = \kappa\,\dot q_s, \qquad \ddot q_m = \kappa\,\ddot q_s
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

Write the full tree's coordinates (every joint, mimic joints included) in terms of the independent ones $y$:

$$
q_{\text{tree}} = G\,y + b
$$

$G$ is the identity, with a $\kappa$ in each mimic joint's row at its source's column. For the Panda's
gripper, with $y = (q_1, \dots, q_7, q_{\text{left}})$:

$$
\begin{pmatrix} q_1 \\ \vdots \\ q_7 \\ q_{\text{left}} \\ q_{\text{right}} \end{pmatrix}
= \begin{pmatrix} I_7 & 0 \\ 0 & 1 \\ 0 & 1 \end{pmatrix}
\begin{pmatrix} q_1 \\ \vdots \\ q_7 \\ q_{\text{left}} \end{pmatrix}
$$

Every algorithm is the tree's algorithm **projected onto $y$**. Articulus never forms $G$: each algorithm
applies it in its own way.

| Algorithm | How it handles mimic joints | Equals |
|---|---|---|
| kinematics, velocities, accelerations | evaluates the mimic body at $\kappa q_s + \beta$, $\kappa\dot q_s$, $\kappa\ddot q_s$ | the tree's, at the implied state |
| Jacobians, COM Jacobian, their time derivatives | adds the mimic's column, times $\kappa$, to its source's column | $J_{\text{tree}}\,G$ |
| RNEA | adds the mimic's torque, times $\kappa$, to its source's, in the same backward pass | $G^{\mathsf T}\,\mathrm{RNEA}_{\text{tree}}(Gy + b, G\dot y, G\ddot y)$ |
| CRBA, dense derivatives | runs on the tree, then adds each entry onto the independent coordinates | $G^{\mathsf T} M_{\text{tree}}\, G$ |
| ABA, inverse mass matrix | a cluster recursion (below) | $(G^{\mathsf T} M_{\text{tree}} G)^{-1}(\dots)$ |

## ABA: clusters

ABA cannot just fold a mimic joint into its source: it eliminates one joint at a time, from the leaves up,
and a mimic joint is not independent of its source. Articulus uses **constraint embedding** (Chignoli et
al., 2024, for the special case of mimic joints):

- **A cluster** is a source joint and its mimic joints. Its acceleration, $y = \ddot q_s$, is one unknown
  shared by all of them.
- **The open variable.** $y$ is not eliminated at the source's body, as an ordinary coordinate would be.
  Every body on the paths from the cluster's bodies up to their **lowest common ancestor** $L$ carries $y$
  along, as extra columns of its articulated-body quantities.
- **At $L$**, every body that moves with $y$ has contributed, so $y$ is eliminated there like an ordinary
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

The orange bodies carry $y$; the dashed ones run plain ABA. The two passes:

1. **Backward pass (leaves to root).** Each body on a cluster's path:
    - adds its own column $c = \kappa\,S$ (its joint's motion times its multiplier) to the open variable's
      terms;
    - eliminates its regular coordinates, as plain ABA does, with the open variable as an extra border;
    - passes the open variable's terms on to its parent.
2. **At $L$:** solves for $y$, a small dense solve of the size of the open variables.
3. **Forward pass (root to leaves).** Recovers each body's acceleration as plain ABA does, and the mimic
   joints' accelerations as $\kappa_i\,y$.

??? note "The equations"

    With $A$ the acceleration before a body's own joint acts, each body on a cluster's path satisfies, in its
    own frame,

    $$
    f = I^A A + p^A + U_y\,y, \qquad U_y^{\mathsf T}A + D_y\,y = e
    $$

    where $f$ is the force from the parent, and the second relation collects the equations of $y$,
    $\sum_b c_b^{\mathsf T} f_b = \tau_y$, with $c_b = \kappa_b s_b$ the column body $b$ contributes.

    - **A body's own column:** $U_y \mathrel{+}= I^A c$, $D_y \mathrel{+}= c^{\mathsf T}U_y^{\text{children}} +
      U_y^{\text{children}\,\mathsf T}c + c^{\mathsf T}I^A c$, $e \mathrel{+}= \tau_y - c^{\mathsf T}p^A$.
    - **Eliminating a regular coordinate** with the bordered system $D\ddot q = u - U^{\mathsf T}A -
      S^{\mathsf T}U_y\,y$: $U_y \mathrel{-}= U D^{-1} S^{\mathsf T} U_y$, $D_y \mathrel{-}= U_y^{\mathsf T} S D^{-1}
      S^{\mathsf T} U_y$, $e \mathrel{-}= U_y^{\mathsf T} S D^{-1} u$.
    - **At $L$:** $y = D_y^{-1}(e - U_y^{\mathsf T}A)$.

## The inverse mass matrix

The same recursion with one right-hand side per independent coordinate (a unit force on it), position only
and in the world frame like the plain one:

- **Pass 2 (leaves to root)** carries, for every column of a body's subtree, the bias force and the
  right-hand side of each open variable. A body adds its own open column, eliminates its regular
  coordinate, and eliminates the variables whose lowest common ancestor it is.
- **Pass 3 (root to leaves)** recovers the eliminated variables, then the regular coordinates, and adds
  $c\,y$ to the motion of the bodies that carry an open column. The source's row of $M^{-1}$ is $y$.

??? note "The equations"

    Pass 2: $e_j \mathrel{+}= \delta_j - c^{\mathsf T}P_j$ for a body's own open column; $D^{-1}u$ with
    $u = \delta - S^{\mathsf T}P$ and $e_j \mathrel{-}= W^{\mathsf T}D^{-1}u$ for its regular coordinate; and for
    the variables $E$ it eliminates, $z = D_{EE}^{-1}e_E$, $P_j \mathrel{+}= U_E z$, $e_O \mathrel{-}= D_{OE}z$.

    Pass 3: $y_E = z - D_{EE}^{-1}(U_E^{\mathsf T}A + D_{EO}y_O)$, then $D^{-1}(U^{\mathsf T}A + Wy)$ is
    subtracted from the regular coordinates.

## CRBA and the derivatives

There is no elimination to embed, so these use the projection directly:

- **The tree layout:** the plain algorithm runs on the tree with every mimic joint promoted to a coordinate
  (`Model::tree_nv()`).
- **The projection:** each entry is added onto the independent coordinates,
  $M_r[\pi(i)][\pi(j)] \mathrel{+}= w_i w_j M[i][j]$, with $\pi$ the tree-to-public map and $w = \kappa$ for
  mimic coordinates (else 1). No $G$ and no dense tree-sized matrix is formed.
- **`aba_derivatives`** combines the cluster ABA, the cluster $M^{-1}$ and the projected RNEA derivatives:
  $\partial a/\partial x = -M_r^{-1}\,\partial\tau_r/\partial x$ (Carpentier and Mansard, RSS 2018, on the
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
