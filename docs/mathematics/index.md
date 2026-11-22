# Mathematics

This section derives Articulus's algorithms and their analytical derivatives, from spatial algebra
to the tangent and adjoint recursions used in learning pipelines. It assumes familiarity with linear
algebra and multivariable calculus; the geometry chapters establish the manifold conventions.

The chapters and the [Mathematics and algorithms PDF](../articulus_math.pdf) share their LaTeX sources.
Equation numbers on the website use a chapter-local scheme; links resolve within this web edition.
The [derivation coverage](coverage.md) maps algorithm families to their mathematics and verification.
API usage belongs in [Differentiation](../differentiation/index.md) and the [Guides](../guides/index.md).

## A reading path for differentiable robotics

1. Fix the [frames and tangent conventions](conventions.md), then review
   [spatial algebra](spatial.md).
2. Read [differentials, JVPs, and adjoints](derivative-products.md) for the linear-map viewpoint,
   local transposition rules, and correctness checks.
3. Follow [RNEA](rnea.md) and [ABA](aba.md) from their equations of motion to their tree recursions.
4. Derive the [JVPs](jvp.md) and [VJPs](vjp.md), including the residual equation, the evaluation at
   the ABA-consistent acceleration, and reuse of the articulated-body factors.
5. Compose those products through [simulation and learning](simulation-and-learning.md): manifold
   integration, a semi-implicit step, rollout sensitivities, backward adjoints, and a learned policy.

## Foundations

<a id="part:foundations"></a>
<a id="part:geometry"></a>

[How to read and attribution](how-to-read.md), [problem formulation](problem.md),
[conventions](conventions.md), [manifolds](manifolds.md), [spatial algebra](spatial.md),
[geometric derivatives](differentiating.md), and
[configuration derivatives](configuration-derivatives.md).

## Kinematics

<a id="part:kinematics"></a>

[Robot model and running example](model.md), [forward kinematics](kinematics.md),
[Jacobians](jacobians.md), [center of mass and Jacobian time derivatives](center-of-mass.md), and
[kinematic JVPs and VJPs](kinematics-derivatives.md).

## Dynamics

<a id="part:dynamics"></a>

[RNEA](rnea.md), [ABA](aba.md), [CRBA](crba.md), [inverse mass matrix](inverse-mass-matrix.md),
[armature, damping, and friction](joint-dynamics.md), [nonlinear effects and energies](nonlinear-effects.md),
[centroidal dynamics](centroidal.md), [contacts](contacts.md), and
[constrained dynamics and impulses](constrained-dynamics.md).

## Analytical derivatives

<a id="part:derivatives"></a>

[Derivative preliminaries](derivatives-preliminaries.md), [products and adjoints](derivative-products.md),
[dense RNEA derivatives](rnea-derivatives.md), [dense ABA derivatives](aba-derivatives.md),
[JVPs](jvp.md), [VJPs](vjp.md), [mass products](mass-matrix-products.md),
[kinematic derivatives](kinematics-derivatives.md), [Coriolis and centroidal derivatives](quantity-derivatives.md),
and [constrained derivatives](constrained-derivatives.md).

## Mimic joints

<a id="part:mimic"></a>

[Reduced coordinates](mimic-definition.md), [constraint-embedding ABA](mimic-aba.md), and
[reduced derivatives](mimic-derivatives.md).

## Simulation and learning

<a id="part:learning"></a>

[Time steps, rollouts, and policy derivatives](simulation-and-learning.md).

## Reference

[Numerical limits](numerical-limits.md), [verification identities](identities.md),
[formula reference](formula-reference.md), and [scientific and software references](references.md).
