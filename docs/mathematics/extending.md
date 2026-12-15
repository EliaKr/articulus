# Add more features

**Build:** a center of mass, kinetic energy, and one constrained acceleration solve.

You now have a complete fixed-base dynamics implementation and its first derivatives. New features
often reuse pieces you already understand. Here are three examples, with a path to the more general
algorithms in Articulus.

## Find the center of mass

A robot's center of mass is the mass-weighted average of its links' centers. First find each center
in world coordinates using the point transforms from lesson 2. Write $\boldsymbol{r}_i^{\mathrm{world}}$ and
$\boldsymbol{R}_i^{\mathrm{world}}$ for the origin and rotation of link $i$ in world axes. Then average:

$$
\boldsymbol{c}=\frac{\sum_i m_i(\boldsymbol{r}_i^{\mathrm{world}}+\boldsymbol{R}_i^{\mathrm{world}} \boldsymbol{c}_i^{\mathrm{local}})}{\sum_i m_i}.
$$

For our running pose, the first rod's center is $[0.5,0,0]$ and the second's is $[1,0.5,0]$.
Equal masses give $\boldsymbol{c}=[0.75,0.25,0]$. The mass, local center, and link pose each have a separate role.

## Calculate kinetic energy

For one translating mass, kinetic energy is $mv^2/2$. A robot's mass matrix generalizes that rule:

$$
T=\frac{1}{2}\boldsymbol{v}^{\mathsf T}\boldsymbol{M}(\boldsymbol{q})\boldsymbol{v}.
$$

For $\boldsymbol{v}=[1,0]$ at the running pose, $T=(1/2)(5/3)=5/6$ joules. This is energy, not torque.

```python
--8<-- "docs/mathematics/code/robot.py:com_energy"
```

The helper `world_poses` composes parent and child poses just as lesson 2 described. The mass and
local-center lists are explicit inputs here; a larger model could store them alongside the inertias.

Potential energy in constant gravity is $V=-m_{\mathrm{total}}\boldsymbol{g}^{\mathsf T}\boldsymbol{c}$. It is $4.905$ joules
for the same pose. Its angle derivative gives the holding torques. Try checking that relationship
with a central difference and RNEA at rest.

## Keep the hand at a fixed height

Imagine a support that can push or pull the hand vertically. It supplies an unknown vertical force
$\lambda$. From lesson 3, its applied joint torque is $\boldsymbol{J}_y^{\mathsf T}\lambda$, where $\boldsymbol{J}_y$ is the
y row of the hand Jacobian. The equations of motion become

$$
\boldsymbol{M}\boldsymbol{a}+\boldsymbol{h}=\boldsymbol{\tau}+\boldsymbol{J}_y^{\mathsf T}\lambda.
$$

A fixed hand height also requires zero vertical velocity: $\boldsymbol{J}_y\boldsymbol{v}=0$. Differentiating that condition
introduces the changing Jacobian:

$$
\boldsymbol{J}_y\boldsymbol{a}+\dot{\boldsymbol{J}}_y\boldsymbol{v}=0.
$$

The first term changes joint speeds; the second changes the geometry while those joints move.
We can differentiate each entry of our explicit planar Jacobian to calculate $\dot{\boldsymbol{J}}_y$.
This is another application of the product rule from lesson 9.

We now have three unknowns: two joint accelerations and one support force. Stack the equations:

$$
\begin{bmatrix}\boldsymbol{M}&-\boldsymbol{J}_y^{\mathsf T}\\\boldsymbol{J}_y&0\end{bmatrix}
\begin{bmatrix}\boldsymbol{a}\\\lambda\end{bmatrix}
=\begin{bmatrix}\boldsymbol{\tau}-\boldsymbol{h}\\-\dot{\boldsymbol{J}}_y\boldsymbol{v}\end{bmatrix}.
$$

The minus sign moves the applied support force to the left. The zero in the bottom-right block
means that the height-acceleration equation has no force variable directly.

```python
--8<-- "docs/mathematics/code/robot.py:constraint"
```

At rest in our running pose, zero motor torque now gives $\boldsymbol{a}=[0,0]$ and upward support force
$\lambda=14.715$ N. Compare this with the freely falling acceleration from lesson 8.

This is an **instantaneous bilateral constraint**: it can push or pull. Start with a velocity
satisfying $\boldsymbol{J}_y\boldsymbol{v}=0$. Maintaining a chosen height over a finite-step simulation also requires dealing
with numerical position and velocity drift. The advanced reference covers constraint stabilization,
impulses, and derivative solves. This small example does not detect collisions or choose contacts.

```sh
python3 docs/mathematics/code/check_lessons.py extensions
```

## Try it

What happens at the straight-up pose $\boldsymbol{q}=(\pi/2,0)$? Inspect $\boldsymbol{J}_y$ before running the solve.

??? success "Check your answer"

    Both entries of $\boldsymbol{J}_y$ are zero, up to rounding. At that pose a first-order angle change cannot
    move the hand vertically. The force is not uniquely determined by these equations, and the
    stacked matrix loses rank. A tiny numerical value from cosine is not a meaningful inverse.
    This is why constraint solvers need explicit rank and conditioning policies.

## Differentiate a constraint using the same solve idea

For any system $\boldsymbol{K}(\boldsymbol{x})\boldsymbol{z}(\boldsymbol{x})=\boldsymbol{b}(\boldsymbol{x})$, differentiate both sides:

$$
\boldsymbol{K}\delta \boldsymbol{z}=\delta \boldsymbol{b}-(\delta \boldsymbol{K})\boldsymbol{z}.
$$

To pull back an output seed $\bar{\boldsymbol{z}}$, solve $\boldsymbol{K}^{\mathsf T}\boldsymbol{w}=\bar{\boldsymbol{z}}$ and collect coefficients from
$\boldsymbol{w}^{\mathsf T}(\delta \boldsymbol{b}-(\delta \boldsymbol{K})\boldsymbol{z})$. This is the same logic that produced ABA's JVP and VJP.
Here $\boldsymbol{z}$ includes both acceleration and force. The derivation needs a locally well-defined solve;
the singular straight-up example does not satisfy that assumption.

## Where to go next

The [coverage map](coverage.md) connects these lessons to Articulus. The
[mathematics PDF](../articulus_math.pdf) develops the general versions: multi-degree-of-freedom joints,
floating bases and manifold integration, COM Jacobian derivatives, energies, Coriolis and centroidal
quantities, external forces, constrained dynamics, impulses, and mimic joints.

A useful implementation exercise is to add one feature to this small code and verify it with a
second method. For example, compare an energy derivative with the gravity torques, a mass-product
JVP with a difference of RNEA JVPs, or a constrained solution with the residual of its stacked equations.

!!! tip "In Articulus"
    Articulus provides `center_of_mass` (with its Jacobian and derivative products), `kinetic_energy` and `potential_energy` (with analytical gradients/VJPs), `constrained_aba` and `impulse_dynamics` (with analytical JVPs, VJPs, and dense derivatives), and `delassus` on every backend. See [Constrained dynamics](../guides/contacts.md#constrained-dynamics), [Centroidal dynamics](../guides/centroidal.md), the [differentiation coverage table](../differentiation/coverage.md), and the [C++ contacts API](../reference/cpp/articulus/contacts.md).

[Return to the course →](course.md)
