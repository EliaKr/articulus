# Mimic joints

A mimic joint is a scalar joint whose coordinate is slaved to another joint:

$$
q_m=\kappa\,q_s+\beta,\qquad \dot q_m=\kappa\,\dot q_s,\qquad \ddot q_m=\kappa\,\ddot q_s.
$$

`Model::add_mimic_body(name, parent, joint, placement, source_body, kappa, beta, ...)`
adds one (the URDF loader does so for `<mimic>` tags with
`UrdfOptions::constrain_mimic_joints`). The mimic joint owns **no coordinates**:
`nq()`, `nv()` and the layout of `q`, `v`, `a`, `tau` exclude it, so the public
state is the independent (active) coordinates $y$ only. A mimic of a mimic is
resolved to the underlying independent joint at build time (multipliers
multiply, offsets compose). The source always has a smaller body index than
the mimic.

With the constant matrix $G$ ($q=Gy+b$; a row per full tree coordinate, $\kappa$
in the mimic rows), the algorithms evaluate the *tree* recursion at the implied
state and project onto the independent coordinates:

- kinematics, velocities, accelerations: the mimic body is evaluated at
  $q_m=\kappa q_s+\beta$, $\dot q_m=\kappa\dot q_s$, $\ddot q_m=\kappa\ddot q_s$;
- RNEA: $\tau=G^{\mathsf T}\,\mathrm{RNEA}_{\mathrm{tree}}(Gy+b,\,G\dot y,\,G\ddot y)$,
  computed in the same backward pass (the mimic's $s_m^{\mathsf T}f_m$ is added
  to its source's torque, scaled by $\kappa$);
- Jacobians: the mimic body's column, scaled by $\kappa$, is added to its source's
  column ($J=J_{\mathrm{tree}}G$); the center-of-mass Jacobian and the time derivatives of
  all Jacobians fold their mimic columns the same way.

`mimic_positions`, `mimic_velocities`, and `mimic_accelerations`
(`algorithm/mimic.hpp`) return the implied $q_m$, $\dot q_m$, $\ddot q_m$ of every
mimic joint (indexed like `Model::mimic_joints()`).

ABA and `inverse_mass_matrix` also avoid forming $G$.

**ABA** is a constraint-embedding recursion (Chignoli et al., 2024; the mimic
special case of a cluster joint). A leader joint $s$ and its mimic joints
$m_i$ ($a_{m_i}=\kappa_i a_s$) form a *cluster*; the leader acceleration
$y=a_s$ stays an open variable of the articulated-body recursion instead of
being eliminated at the leader's body. Every body on the paths from the
cluster's bodies up to their lowest common ancestor $L$ carries $y$ as extra
columns of its Schur complement. With $A$ the acceleration before the body's own
joint acts, each body has, in its own frame,

$$
f = I^A A + p^A + U_y\,y,\qquad U_y^{\mathsf T}A + D_y\,y = e ,
$$

where $f$ is the force from the parent and the second relation collects the $y$
equations $\sum_b c_b^{\mathsf T} f_b=\tau_y$ (with $c_b=\kappa_b s_b$ the column
body $b$ contributes). A body adds its own column ($U_y \mathrel{+}= I^A c$,
$D_y \mathrel{+}= c^{\mathsf T}U_y^{\text{children}}+U_y^{\text{children}\,\mathsf T}c+c^{\mathsf T}I^Ac$,
$e \mathrel{+}= \tau_y-c^{\mathsf T}p^A$), eliminates its regular coordinate with the
bordered system $D\ddot q = u-U^{\mathsf T}A-S^{\mathsf T}U_y\,y$, and passes
$U_y,D_y,e$ on to its parent (for a regular coordinate:
$U_y\mathrel{-}=U D^{-1}S^{\mathsf T}U_y$, $D_y\mathrel{-}=U_y^{\mathsf T}SD^{-1}S^{\mathsf T}U_y$,
$e\mathrel{-}=U_y^{\mathsf T}SD^{-1}u$). At $L$ the variable is eliminated like a joint
coordinate, $y=D_y^{-1}(e-U_y^{\mathsf T}A)$, and the forward pass then recovers the
mimic accelerations as $\kappa_i y$. Bodies outside the clusters' paths take the
ordinary ABA branch, so the cost is a plain ABA plus a small dense block per open
variable on the path (about 1.2x for Talos's 12 mimic joints).

**Minv** is the same recursion with one right-hand side per independent
coordinate (a unit force on it), position-only and in the world frame like the
plain Minv. Pass 2 (leaves to root) carries, for every column $j$ of a body's
subtree, the bias force $P_j$ and the right-hand side $e_j$ of each open
variable: a body adds its own open column ($e_j \mathrel{+}= \delta_j-c^{\mathsf T}P_j$),
eliminates its regular coordinate ($D^{-1}u$ with $u=\delta-S^{\mathsf T}P$,
$e_j \mathrel{-}= W^{\mathsf T}D^{-1}u$) and the variables whose lowest common ancestor it
is ($z=D_{EE}^{-1}e_E$, $P_j \mathrel{+}= U_Ez$, $e_O \mathrel{-}= D_{OE}z$), and adds
everything to its parent. Pass 3 (root to leaves) recovers, per column, the
eliminated variables $y_E=z-D_{EE}^{-1}(U_E^{\mathsf T}A+D_{EO}y_O)$, subtracts
$D^{-1}(U^{\mathsf T}A+Wy)$ from the regular coordinates, and adds $c\,y$ to the
motion of the bodies that carry an open column; the leader's row of Minv is $y$.
Bodies off the clusters' paths run the plain code. The result equals
$(G^{\mathsf T}MG)^{-1}$ and costs the same as the plain Minv of the model
(Talos: 9.6 us with 12 mimic joints, 10.9 us for the independent-joint model
with 12 more coordinates). The workspace holds the scratch for both algorithms
(allocated with the workspace, so calls stay allocation-free). Positivity of the
cluster blocks $D_y$ is checked only under `ARTICULUS_ENABLE_RUNTIME_VALIDATION`,
like the other ABA checks.

**CRBA and the derivatives** have no elimination to embed, so they use the
projection directly: the plain world-frame algorithm runs on the *tree layout*
(every mimic joint promoted to a coordinate, `Model::tree_nv()`), and each entry
of the tree result is accumulated onto the public coordinates,
$M_r[\pi(i)][\pi(j)] \mathrel{+}= w_iw_jM[i][j]$ with $\pi$ the tree-to-public
coordinate map and $w=\kappa$ for mimic coordinates (else 1). This is
$M_r=G^{\mathsf T}MG$ and $\partial\tau_r/\partial x=G^{\mathsf T}(\partial\tau/\partial x_{\text{tree}})G$
evaluated at $(Gy+b,\,G\dot y,\,G\ddot y)$, without forming $G$ or a dense
tree-sized result: the pairs are written straight into the public matrices, so the
work equals the plain algorithm's on the tree. `aba_derivatives` composes the
pieces: the cluster ABA for the primal acceleration, the cluster Minv, and the
projected RNEA derivatives, $\partial a/\partial x=-M_r^{-1}\,\partial\tau_r/\partial x$.
Kinematics run once, Minv reuses the articulated-body quantities the cluster ABA
leaves behind, and the product accumulates each output column in a contiguous
buffer, skipping zero entries of $\partial\tau_r/\partial x$. The chain rule is the
one of Carpentier and Mansard (RSS 2018) applied to the reduced dynamics.
`DerivativeWorkspace` is sized for the tree layout.

**Backends.** Every algorithm supports mimic joints on the scalar CPU, SIMD, and CUDA
backends, with the same public layout (mimic joints add no coordinates):

- The kinematics, Jacobian, RNEA, ABA, and Minv code is shared: the mimic branches sit in
  the backend contexts (`KinematicsContext`, `DynamicsContext`, `JacobianContext`) and the
  cluster algorithms in `core/aba_mimic.hpp` and `core/inverse_mass_matrix_mimic.hpp` reach
  the cluster tables and per-robot scratch through a small accessor interface
  (`mimic_view()`, `mimic_ub()`, ...). SIMD keeps the scratch per worker slot in
  `Workspace::mimic_storage()`; CUDA keeps one contiguous region per environment
  (`Batch::ensure_mimic_cluster_storage()`), with the cluster tables replicated in
  `DeviceModel`. A failing pivot is recorded per lane (SIMD) or poisons the robot (CUDA),
  like the other ABA checks.
- CRBA and the derivatives run the plain algorithm on the *tree layout* and project the
  dense result onto the independent coordinates. `Model::independent_copy()` builds that
  layout as an ordinary model, so the SIMD workspace and the CUDA batch each own a nested
  workspace / batch for it (`Workspace::tree_workspace()`, `Batch::mimic_tree_batch()`); the
  public state is expanded into it and the result projected back with one thread per
  environment.
- The scalar and SIMD backends select the mimic branches at compile time (`HasMimic`), so a
  model without mimic joints runs code that never tests for them. CUDA does the same,
  uniformly across algorithm families: the ABA, Minv, RNEA, forward-kinematics/velocities/
  accelerations, Jacobian, center-of-mass, and Jacobian-time-derivative kernels each
  runtime-select between two compiled `HasMimic` instantiations (`model.nmimic > 0` chooses
  the kernel/instantiation once per launch, uniform across a warp), so a mimic-free model
  never pays the per-body mimic check. CRBA is the one exception by design (see above): it
  always runs the plain algorithm on the tree layout regardless of `nmimic`, since that is a
  different mechanism entirely, not a `HasMimic`-templated kernel.
