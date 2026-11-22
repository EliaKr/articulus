# 12. Add another feature

**Build:** a center of mass, kinetic energy, and one constrained acceleration solve.

You now have a complete fixed-base dynamics implementation and its first derivatives. New features
often reuse pieces you already understand. Here are three examples, with a path to the more general
algorithms in Articulus.

## Find the center of mass

A robot's center of mass is the mass-weighted average of its links' centers. First find each center
in world coordinates using the point transforms from lesson 2. Write $r_i^{\mathrm{world}}$ and
$R_i^{\mathrm{world}}$ for the origin and rotation of link $i$ in world axes. Then average:

$$
c=\frac{\sum_i m_i(r_i^{\mathrm{world}}+R_i^{\mathrm{world}} c_i^{\mathrm{local}})}{\sum_i m_i}.
$$

For our running pose, the first rod's center is $[0.5,0,0]$ and the second's is $[1,0.5,0]$.
Equal masses give $c=[0.75,0.25,0]$. The mass, local center, and link pose each have a separate role.

## Calculate kinetic energy

For one translating mass, kinetic energy is $mv^2/2$. A robot's mass matrix generalizes that rule:

$$
K=\frac12v^{\mathsf T}M(q)v.
$$

For $v=[1,0]$ at the running pose, $K=(1/2)(5/3)=5/6$ joules. This is energy, not torque.

```python
--8<-- "docs/mathematics/code/robot.py:com_energy"
```

The helper `world_poses` composes parent and child poses just as lesson 2 described. The mass and
local-center lists are explicit inputs here; a larger model could store them alongside the inertias.

Potential energy in constant gravity is $E_{\mathrm{pot}}=-m_{\mathrm{total}}g^{\mathsf T}c$. It is $4.905$ joules
for the same pose. Its angle derivative gives the holding torques. Try checking that relationship
with a central difference and RNEA at rest.

## Keep the hand at a fixed height

Imagine a support that can push or pull the hand vertically. It supplies an unknown vertical force
$\lambda$. From lesson 3, its applied joint torque is $J_y^{\mathsf T}\lambda$, where $J_y$ is the
y row of the hand Jacobian. The equations of motion become

$$
Ma+h=\tau+J_y^{\mathsf T}\lambda.
$$

A fixed hand height also requires zero vertical velocity: $J_yv=0$. Differentiating that condition
introduces the changing Jacobian:

$$
J_ya+\dot J_yv=0.
$$

The first term changes joint speeds; the second changes the geometry while those joints move.
We can differentiate each entry of our explicit planar Jacobian to calculate $\dot J_y$.
This is another application of the product rule from lesson 9.

We now have three unknowns: two joint accelerations and one support force. Stack the equations:

$$
\begin{bmatrix}M&-J_y^{\mathsf T}\\J_y&0\end{bmatrix}
\begin{bmatrix}a\\\lambda\end{bmatrix}
=\begin{bmatrix}\tau-h\\-\dot J_yv\end{bmatrix}.
$$

The minus sign moves the applied support force to the left. The zero in the bottom-right block
means that the height-acceleration equation has no force variable directly.

```python
--8<-- "docs/mathematics/code/robot.py:constraint"
```

At rest in our running pose, zero motor torque now gives $a=[0,0]$ and upward support force
$\lambda=14.715$ N. Compare this with the freely falling acceleration from lesson 8.

This is an **instantaneous bilateral constraint**: it can push or pull. Start with a velocity
satisfying $J_yv=0$. Maintaining a chosen height over a finite-step simulation also requires dealing
with numerical position and velocity drift. The advanced reference covers constraint stabilization,
impulses, and derivative solves. This small example does not detect collisions or choose contacts.

```sh
python3 docs/mathematics/code/check_lessons.py extensions
```

## Try it

What happens at the straight-up pose $q=(\pi/2,0)$? Inspect $J_y$ before running the solve.

??? success "Check your answer"

    Both entries of $J_y$ are zero, up to rounding. At that pose a first-order angle change cannot
    move the hand vertically. The force is not uniquely determined by these equations, and the
    stacked matrix loses rank. A tiny numerical value from cosine is not a meaningful inverse.
    This is why constraint solvers need explicit rank and conditioning policies.

## Differentiate a constraint using the same solve idea

For any system $K(x)z(x)=b(x)$, differentiate both sides:

$$
K\delta z=\delta b-(\delta K)z.
$$

To pull back an output seed $\bar z$, solve $K^{\mathsf T}w=\bar z$ and collect coefficients from
$w^{\mathsf T}(\delta b-(\delta K)z)$. This is the same logic that produced ABA's JVP and VJP.
Here $z$ includes both acceleration and force. The derivation needs a locally well-defined solve;
the singular straight-up example does not satisfy that assumption.

## Where to go next

The [coverage map](coverage.md) connects these lessons to Articulus. The
[mathematics PDF](../articulus_math.pdf) develops the general versions: multi-degree-of-freedom joints,
floating bases and manifold integration, COM Jacobian derivatives, energies, Coriolis and centroidal
quantities, external forces, constrained dynamics, impulses, and mimic joints.

A useful implementation exercise is to add one feature to this small code and verify it with a
second method. For example, compare an energy derivative with the gravity torques, a mass-product
JVP with a difference of RNEA JVPs, or a constrained solution with the residual of its stacked equations.

[Return to the course →](index.md)
