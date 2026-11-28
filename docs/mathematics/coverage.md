# From the lessons to Articulus

The website is a course in building small algorithms. The [mathematics PDF](../articulus_math.pdf)
is the advanced mathematical reference. The [API coverage table](../differentiation/coverage.md) and
[C++ API reference](../reference/index.md) record the operations available in the actual library.

| Topic | What the course builds | Where to continue |
|---|---|---|
| Positions and rotations | Explicit planar kinematics and 3D pose composition | [Lessons 2–5](kinematics.md); PDF geometry and kinematics parts |
| Jacobians and force mapping | Planar hand Jacobian and virtual-work pairing | [Lesson 3](jacobians.md); PDF body/frame Jacobians and their derivatives |
| Inverse dynamics | RNEA for a tree of revolute hinges | [Lesson 6](rnea.md); PDF RNEA and dense derivative chapters |
| Mass matrix | Unit-direction construction and CRBA | [Lesson 7](mass-matrix-products.md); PDF CRBA, inverse mass matrix, and products |
| Forward dynamics | Dense reference solver and ABA | [Lessons 7–8](aba.md); PDF articulated-body and mimic-cluster algorithms |
| Analytical derivatives | RNEA JVP/VJP, ABA products through a mass solve | [Lessons 9–10](jvp.md); [short API introduction](../differentiation/index.md) |
| Simulation and learning | Hinge integration, step pullback, control-sequence gradients, feedback gains | [Lesson 11](simulation-and-learning.md); [PyTorch guide](../guides/pytorch.md) |
| Center of mass and energies | World COM, kinetic and potential energy examples | [Lesson 12](extending.md); PDF COM, energy, and quantity-derivative chapters |
| Constraints | One hand-height acceleration constraint and its implicit derivative equation | [Lesson 12](extending.md); PDF constrained dynamics and impulses |
| More joint types and floating bases | The course starts with scalar hinges | PDF manifolds, configuration operations, and their products |
| Coriolis, centroidal quantities, and mimic joints | Follow after the basic engine | PDF dedicated chapters; [library guides](../guides/index.md) |

## Verify your implementation

Run `python3 docs/mathematics/code/check_lessons.py`. Its checks include:

- Numbers worked out by hand for a pendulum and the two-link arm.
- Agreement between CRBA and the unit-direction mass-matrix construction.
- Agreement between ABA and a dense solve, and between RNEA and ABA as inverses.
- Analytical JVPs versus central differences, and VJPs versus both scalar finite differences and JVP pairings.
- Both a planar chain and a nonplanar branching tree at several nonzero-speed states.
- A complete rollout gradient and a feedback-controller parameter gradient against directional differences.
- Energy/gravity consistency and the residuals of the constrained acceleration equations.

These checks validate the teaching implementation. The production library has its own scalar,
SIMD, CUDA, Python, and independent-library tests described in [Testing](../developers/testing.md).

## What is simplified

The teaching model has a fixed base, one local-z revolute joint per body, constant link inertias,
and parent-before-child ordering. The code creates temporary arrays and uses explicit small matrices.
The constraint example is specific to the unit-length planar arm. Time steps and physical parameters
are held fixed when differentiating controls or controller gains.

General joint tangent spaces, quaternion storage, parameter handling, constraint rank policies,
and backend execution need additional design. The PDF and production implementation explain those
choices. They can be studied once the basic recursions and their derivatives are familiar.
