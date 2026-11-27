# Configurations and manifolds

The group operations use ordinary left-to-right composition. Manifold
differences are relative motions from $\boldsymbol{q}_{\mathrm{from}}$ to $\boldsymbol{q}_{\mathrm{to}}$:

$$
\Delta=\boldsymbol{q}_{\mathrm{from}}^{-1}\boldsymbol{q}_{\mathrm{to}}.
$$

The logarithm of $\Delta$ is returned in the tangent layout of that manifold.

Joint integration uses a right increment for group-valued joints:

$$
\boldsymbol{q}_{\mathrm{next}}=\boldsymbol{q}\,\exp(\boldsymbol{v}\,dt).
$$

The tangent is expressed in the joint’s current/body coordinates. `SE(2)` and
`SE(3)` use their corresponding group exponential and logarithm, including the
translational Jacobian coupling. Scalar translational joints are additive.

For `SO(3)` and `SE(3)` joints the increment is a quaternion product, so the
result stays on the same sign of the quaternion as the input: $\boldsymbol{q}_{\mathrm{next}}$ tends to
$\boldsymbol{q}$, not to $-\boldsymbol{q}$, as $dt$ goes to zero, a trajectory never flips sign, and a
configuration stored as $-\boldsymbol{q}$ stays stored as $-\boldsymbol{q}$. Scalar, SIMD and CUDA agree on
this, coefficient for coefficient, so raw $\boldsymbol{q}$ values can be compared or logged
across backends. The stored norm does not drift: each call
normalizes its input, so the result is unit to within a few eps. `SE3`
integration is $\boldsymbol{t}+\boldsymbol{R}(\boldsymbol{q})\boldsymbol{J}(\boldsymbol{\omega})\boldsymbol{p}$ for the translation with $\boldsymbol{J}$ applied directly,
and shares one half-angle sine/cosine with the quaternion increment.

`SO(2)` logarithms and the `ContinuousRotationJoint` scalar configuration are
principal angles in $[-\pi,\pi]$. A continuous joint can therefore be integrated
through any number of turns without an unbounded stored configuration; crossing
the branch cut changes the stored representative, while `difference` returns
the shortest principal relative angle. `RevoluteJoint` remains an unwrapped
scalar joint for applications that need an accumulated angle.

`SO(3)` joint configurations are unit quaternions in $(w, x, y, z)$ order. The
input quaternion is normalized when consumed by a pose or integration operation.
The quaternion sign ambiguity is handled by the logarithm choosing the
non-negative scalar representative, so $\boldsymbol{q}$ and $-\boldsymbol{q}$ denote the same rotation.
`Quaternion::log` uses `atan2` and a small-angle Taylor expansion. `SO3::log`
operates directly on the matrix: it uses the antisymmetric part and `atan2` in
the regular case, a Taylor expansion near identity, and diagonal-based axis
recovery near pi. `SE3::log` applies the corresponding inverse translational
Jacobian, so rotational and translational components remain coupled correctly.

The `SE(3)`/`SE(2)` exponentials, logarithms and the `SO(3)` Jacobians never
evaluate $1-\cos(\theta)$ directly, because it cancels for small angles (about
200 float eps near 1.7 degrees, and up to ~7e4 double eps at 1e-3 rad). They use
the half-angle forms $1-\cos(\theta)=2\sin^2(\theta/2)$,
$\sin(\theta)=2\sin(\theta/2)\cos(\theta/2)$, and
$(\theta/2)\cot(\theta/2)$ for the inverse
Jacobian, with a Taylor expansion only below the small-angle cutoff. Every one of
them stays within about 3 eps of a long-double reference at all angles in
$(0,\pi]$, for `float` and `double`, in the scalar, SIMD and CUDA backends. The
exponential and the left Jacobian share one sine/cosine (`SO3::exp_coefficients`),
and `SE3::exp` applies the Jacobian to the translation without forming the
matrix.

## Manifold Jacobians for differentiation

Beyond `exp`/`log`/`integrate`/`difference`, `SO3`/`SE3` expose the matrix-free
building blocks needed to differentiate through pose-valued quantities without
ever materializing a dense $6\times6$ (or $3\times3$) Jacobian, and without the
quaternion--translation storage itself carrying a gradient:

- `SE3::exp_right_jacobian_action`/`_transpose_action`: the JVP/VJP of `exp`,
  $\boldsymbol{J}_r^{\mathrm{SE}(3)}(\boldsymbol{\mathcal{X}})\,\delta\boldsymbol{\mathcal{X}}$ and its transpose.
- `SE3::log_right_jacobian_action`/`_transpose_action`: the same for `log`,
  equal to $[\boldsymbol{J}_r^{\mathrm{SE}(3)}(\log \boldsymbol{g})]^{-1}$ but evaluated by its own
  closed form (reusing `SO3::right_jacobian_inverse`), not by inverting the
  exponential's Jacobian.
- `SE3::adjoint_transpose`: the transpose of `adjoint`.
- `SE3::compose_jvp`/`compose_vjp`, `inverse_jvp`/`inverse_vjp`,
  `act_jvp`/`act_vjp`, and `log`/`log_jvp`/`log_vjp` (an overload of `log()`
  taking two poses, the logarithmic residual $\log(\boldsymbol{Q}^{-1}\boldsymbol{P})$ — `log(P) == log(P, identity)`):
  each a short combination of the above, so the only new
  closed-form math is in the two right-Jacobian functions.
- `SE3::from_gram_schmidt`/`_jvp`/`_vjp`: the 6D-rotation-plus-translation
  decoder (nine raw coordinates $\boldsymbol{z}=(\boldsymbol{a},\boldsymbol{b},\boldsymbol{t})$, a Gram-Schmidt-orthonormalized
  rotation plus a direct translation) and its own matrix-free JVP/VJP — new
  closed-form math (not a combination of the functions above), derived from
  reversing the same normalizations, projection and cross products as the
  forward map.

In C++ this two-pose logarithm is an overload named `log`, like the one-pose
form (`SO(3)`'s `log3`/`SE(3)`'s `log6` naming convention — 3 or 6 output
numbers — only applies to the Python bindings' function *names*, where
overloading on argument count isn't available: `articulus.manifold.se3_log6`
and `articulus.torch.log6` both take an optional second pose).

Every one of these is checked against Pinocchio's `Jexp6`/`Jlog6`, against
finite differences of the corresponding primal operation, and against the
JVP/VJP adjoint identity $\langle\bar{\boldsymbol{y}},\boldsymbol{J}\boldsymbol{v}\rangle=\langle \boldsymbol{J}^{\mathsf T}\bar{\boldsymbol{y}},\boldsymbol{v}\rangle$, in `tests/pinocchio/lie_tests.cpp`. Derivations are in the
[math guide](../articulus_math.pdf) (Sections "Derivation of the SE(3) exponential and its Jacobians" and
"Differentiating geometric operations").

`SO3` and `SE2` have the identical set of functions (`exp_right_jacobian_action`/
`_transpose_action`, `adjoint`/`adjoint_transpose`, `compose_jvp`/`compose_vjp`,
`inverse_jvp`/`inverse_vjp`, `act_jvp`/`act_vjp`, `log`/`log_jvp`/`log_vjp`), by
two different low-risk routes rather than two fresh derivations:

- `SO3`'s versions are direct simplifications of `SE3`'s math with the
  translation terms dropped (`exp_right_jacobian_action` is just
  `right_jacobian(phi) * direction`, reusing the already-existing $\boldsymbol{J}_l$/$\boldsymbol{J}_r$;
  `adjoint(w)` is just `act(w)`, since $\operatorname{Ad}_{\boldsymbol{R}}=\boldsymbol{R}$ for SO(3)). Checked
  against Pinocchio's `Jexp3`/`Jlog3` directly, the same way `SE3`'s were
  against `Jexp6`/`Jlog6`.
- `SE2`'s versions are computed by embedding the pose/tangent as the
  z-axis-rotation, zero-z-translation subgroup of SE(3) (`SE2::to_se3`,
  `to_twist6`/`from_twist6`) and calling `SE3`'s already-validated functions,
  rather than re-deriving SE(2)'s own Jacobian coefficients — this is exact,
  not an approximation (the embedding's translation Jacobian reduces to
  exactly SE(2)'s own $a, b$ coefficients for a pure z-rotation; see
  `se2.hpp`'s comment on `to_se3`). Checked by first confirming the embedding
  reproduces SE(2)'s own native `exp`/`log`/`compose`/`act` exactly, then the
  same finite-difference/adjoint-identity checks as everywhere else.

`SO3::from_gram_schmidt`/`_jvp`/`_vjp` and `SE2::from_gram_schmidt`/`_jvp`/`_vjp` extend the
decoder to those two groups as well, by two different routes again:

- `SO3`'s is an exact textual trim of `SE3::from_gram_schmidt`'s own formulas (the translation
  terms $\boldsymbol{t}$ / $\delta\boldsymbol{v}$ simply removed): six raw coordinates $\boldsymbol{z}=(\boldsymbol{a},\boldsymbol{b})$ in place of nine.
- `SE2`'s is new, direct math rather than an SE(3) embedding: 2D rotation needs only one
  direction vector, so there is no Gram-Schmidt projection step and no "Q"-correction term at all
  (`SO(2)` is abelian) — four raw coordinates $\boldsymbol{z}=(\boldsymbol{a},\boldsymbol{t})$. Checked by finite difference of the
  primal plus the JVP/VJP adjoint identity, since neither Pinocchio nor the SE(3)-embedding trick
  gives an independent cross-check for this one function.

**C++ API reference:** [Manifolds & Lie groups](../reference/cpp/articulus/manifold.md), [Configuration operations](../reference/cpp/articulus/configuration.md).
