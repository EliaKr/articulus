# 7. Find the mass matrix

**Build:** a mass matrix, a first forward-dynamics solver, and then CRBA.

RNEA tells us which torques produce chosen accelerations. To simulate a robot, we want the other
direction: given torques, find accelerations. Before learning a fast tree solver, we will build a
small matrix and solve an ordinary system of linear equations.

## Separate the acceleration-dependent part

Keep the angles and speeds fixed. Doubling every acceleration doubles the *additional* inertia
torque. Gravity and speed-dependent effects do not change. This gives

$$
\boldsymbol{\tau}=\boldsymbol{M}(\boldsymbol{q})\boldsymbol{a}+\boldsymbol{h}(\boldsymbol{q},\boldsymbol{v}).
$$

$\boldsymbol{M}$ is the **mass matrix**. For our two joints it has two rows and two columns. Entry $M_{ij}$
tells us the additional torque at joint $i$ for one unit of acceleration at joint $j$.
The vector $\boldsymbol{h}$ collects the torque needed at zero joint acceleration.

Ask RNEA for that zero-acceleration torque:

$$
\boldsymbol{h}(\boldsymbol{q},\boldsymbol{v})=\operatorname{RNEA}(\boldsymbol{q},\boldsymbol{v},0).
$$

Now set speed to zero and accelerate only joint 1 by one rad/s². Subtract the zero-acceleration
result. The remainder is column 1 of $\boldsymbol{M}$. Repeat with joint 2 to get column 2:

$$
\boldsymbol{M}_{:,j}=\operatorname{RNEA}(\boldsymbol{q},0,\boldsymbol{e}_j)-\operatorname{RNEA}(\boldsymbol{q},0,0).
$$

$\boldsymbol{e}_j$ is a vector with a 1 at position $j$ and zeros elsewhere. These are **unit directions**.
This subtraction is exact algebra, not a small-step approximation: inverse dynamics is linear in
acceleration once its bias is removed.

## Implement the simple version first

```python
--8<-- "docs/mathematics/code/robot.py:mass_columns"
```

`np.eye(n)` contains all the unit directions. `np.column_stack` puts the result vectors next to one
another. `np.linalg.solve(M, rhs)` finds the vector whose product with `M` equals `rhs`; it does not
require us to calculate `np.linalg.inv(M)`.

At our running pose,

$$
\boldsymbol{M}=\begin{bmatrix}5/3&1/3\\1/3&1/3\end{bmatrix},\qquad \boldsymbol{h}=[14.715,0]^{\mathsf T}.
$$

For acceleration $[1,2]$, the product $\boldsymbol{M}\boldsymbol{a}$ is $[7/3,1]$. Add the holding torques to recover
RNEA's result $[17.04833333,1]$.

To release the arm, set both motor torques to zero and solve $\boldsymbol{M}\boldsymbol{a}=-\boldsymbol{h}$:

$$
\boldsymbol{a}=[-11.03625,11.03625]^{\mathsf T}.
$$

The second acceleration is relative to link 1. A positive value here does not mean that link 2
has that acceleration relative to the world independently of link 1.

## A second construction: collect inertias instead of rerunning RNEA

The **composite rigid-body algorithm**, or **CRBA**, constructs the same $\boldsymbol{M}$ more directly.
Imagine locking the relative joints of a subtree at their current angles. The subtree now behaves
like one body when moved through its root. Its combined spatial inertia is

$$
\boldsymbol{\mathcal{I}}_i^C=\boldsymbol{\mathcal{I}}_i+\sum_{j\ \mathrm{child\ of}\ i}\operatorname{Ad}_{\boldsymbol{T}_j}^{\mathsf T}\boldsymbol{\mathcal{I}}_j^C \operatorname{Ad}_{\boldsymbol{T}_j}.
$$

Why those transforms? A parent motion $\boldsymbol{\mathcal{V}}$ gives the locked child motion $\operatorname{Ad}_{\boldsymbol{T}_j}\boldsymbol{\mathcal{V}}$. Its kinetic energy
is $\tfrac{1}{2}(\operatorname{Ad}_{\boldsymbol{T}_j}\boldsymbol{\mathcal{V}})^{\mathsf T}\boldsymbol{\mathcal{I}}_j^C(\operatorname{Ad}_{\boldsymbol{T}_j}\boldsymbol{\mathcal{V}})$, so the inertia seen from the parent is
$\operatorname{Ad}_{\boldsymbol{T}_j}^{\mathsf T}\boldsymbol{\mathcal{I}}_j^C \operatorname{Ad}_{\boldsymbol{T}_j}$. Child contributions add.

Process children before parents. At link $i$:

1. Its composite inertia already includes every descendant.
2. A unit hinge acceleration produces subtree wrench $\boldsymbol{\mathcal{F}}^{\mathrm{unit}}=\boldsymbol{\mathcal{I}}_i^C \boldsymbol{\mathcal{S}}$.
3. Project it onto the hinge to obtain $M_{ii}=\boldsymbol{\mathcal{S}}^{\mathsf T}\boldsymbol{\mathcal{F}}^{\mathrm{unit}}$.
4. Carry that force up the ancestor chain. Each projection gives the corresponding off-diagonal entry.
5. Add this link's composite inertia to its parent.

The mass matrix is symmetric: the coupling between joints $i$ and $j$ is the same in both directions.
This also follows from kinetic energy $T=\tfrac{1}{2}\boldsymbol{v}^{\mathsf T}\boldsymbol{M}\boldsymbol{v}$, a sum of symmetric inertia
contributions. We therefore fill both $M_{ij}$ and $M_{ji}$ together.

```python
--8<-- "docs/mathematics/code/robot.py:crba"
```

This is actual CRBA. The earlier unit-direction construction is a useful independent check for it.
Both are small enough to inspect on our two-joint arm.

```sh
python3 docs/mathematics/code/check_lessons.py mass
```

## Try it

Implement the unit-direction construction yourself before reading CRBA's code. Then compare both
matrices at a few random angles. What changes if gravity changes?

??? success "Check your answer"

    Neither mass matrix changes with gravity or speed. Those belong to the bias. Check that
    `M` equals `M.T` and that both constructions agree. For a moving state, verify that
    `rnea(model, q, speed, acceleration)` equals `M @ acceleration + bias`.

The unit-direction version uses one RNEA call per joint, plus the bias call. CRBA avoids that
repeated motion calculation, but still creates a dense matrix. In the next lesson, we will solve
for acceleration without creating that matrix at all.

For multiplying by $\boldsymbol{M}$ without storing it, use RNEA at zero speed and zero gravity with acceleration
set to the input vector. For $\boldsymbol{M}^{-1}$ times a vector, [lesson 9](jvp.md) will reuse ABA as a solve.

!!! tip "In Articulus"
    Use `articulus.crba(model, q)` for the dense mass matrix, `articulus.inverse_mass_matrix(model, q)` for $\boldsymbol{M}(\boldsymbol{q})^{-1}$ without a dense solve, and `articulus.mass_matvec` / `articulus.inverse_mass_matvec` for matrix-free products. See [Tutorial 4: Dynamics](../tutorials/04-dynamics.md) and the [C++ dynamics API](../reference/cpp/articulus/dynamics.md).

[Next: eliminate joints and implement ABA →](aba.md)
