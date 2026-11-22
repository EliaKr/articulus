# 8. Simulate without the mass matrix

**Build:** forward dynamics using the articulated-body algorithm, or **ABA**.

You apply a motor torque to the elbow. Both rods accelerate: the elbow pushes on the first rod as
well as turning the second. Solving one isolated equation per motor misses that coupling. Our dense
solver captured it in $M$. ABA captures the same coupling in small summaries passed along the tree.

![ABA first measures motion, then eliminates unknown joint accelerations from leaves to root, and finally recovers them from root to leaves](figures/aba-elimination.svg)

The key idea is to **solve a child's equation symbolically before its parent's acceleration is known**.
Keep that parent acceleration as a placeholder, and report how much force the child will require for
any value of it. Once the root is solved, substitute actual values back down the tree.

## Try elimination with only two numbers

At our running pose, zero speed, and zero applied motor torque, [lesson 7](mass-matrix-products.md)
gave these two equations:

$$
\frac53 a_1+\frac13 a_2=-14.715,\qquad
\frac13 a_1+\frac13 a_2=0.
$$

The second equation says $a_2=-a_1$. Substitute it into the first:

$$
\left(\frac53-\frac{(1/3)^2}{1/3}\right)a_1=-14.715,
\qquad \frac43a_1=-14.715.
$$

Now solve $a_1=-11.03625$, then recover $a_2=11.03625$. No simultaneous solve remains. The
subtraction is the **Schur complement**: removing an unknown changes the coefficient of the
remaining equation. ABA performs this elimination with six-component body quantities, so the
same operation works on any tree without storing the dense matrix.

The equations use human joint numbers 1 and 2; the Python arrays store them at indices 0 and 1.

## What information can a subtree send to its parent?

RNEA computed a wrench once the acceleration was known. ABA needs a rule valid for an acceleration
we have not chosen yet. For a leaf, Newton–Euler already gives one:

$$
F=\mathcal I A+b,\qquad b=V\times^*(\mathcal I V).
$$

$A$ is unknown, while $V$ and $b$ are known from the velocity pass. This is an **affine law**:
a matrix times the unknown, plus a known offset. For example, $2a+3$ is an affine law in $a$.

After eliminating its descendants, a link has the same kind of law:

$$
F_i=\mathcal I_i^A A_i+b_i^A.
$$

The superscript A means “articulated.” $\mathcal I_i^A$ and $b_i^A$ summarize the entire subtree
whose descendant motors have specified torques and whose descendant joints can accelerate.
Only a six-by-six matrix and a six-vector are needed, however many links that subtree contains.
The current joint's acceleration is still present; it is the next unknown to eliminate.

## Separate the acceleration the parent causes from the joint's own

Let $T_i=T_{i\leftarrow\pi(i)}$. The acceleration rule from RNEA is

$$
A_i=A_i^0+S a_i,\qquad
A_i^0=\operatorname{Ad}_{T_i}A_{\pi(i)}+\gamma_i,
\qquad \gamma_i=V_i\times(Sv_i).
$$

$A_i^0$ is the acceleration this link would have if its joint acceleration were zero, at the current
joint speed. The superscript 0 refers to that joint acceleration; the link may still accelerate
because its parent moves or because $\gamma_i$ is nonzero.

Substitute this into the subtree law and project onto the hinge:

$$
\begin{aligned}
\tau_i&=S^{\mathsf T}F_i\\
&=S^{\mathsf T}\mathcal I_i^A A_i^0
 +(S^{\mathsf T}\mathcal I_i^A S)a_i+S^{\mathsf T}b_i^A.
\end{aligned}
$$

Define three quantities we can calculate before knowing the parent acceleration:

| Quantity | Definition | Meaning |
| --- | --- | --- |
| $U_i$ | $\mathcal I_i^A S$ | Wrench response to unit acceleration at this hinge |
| $d_i$ | $S^{\mathsf T}U_i$ | Inertia seen along this hinge's allowed motion |
| $u_i$ | $\tau_i-S^{\mathsf T}b_i^A$ | Applied hinge torque after subtracting the known bias |

$U_i$ has six entries. $d_i$ and $u_i$ are scalars for our one-hinge joints. Since the inertia is
symmetric, $S^{\mathsf T}\mathcal I_i^A=U_i^{\mathsf T}$. The hinge equation becomes

$$
u_i=U_i^{\mathsf T}A_i^0+d_i a_i,
\qquad \boxed{a_i=\frac{u_i-U_i^{\mathsf T}A_i^0}{d_i}.}
$$

Read this as “available torque, minus the torque already demanded by parent motion, divided by
hinge inertia.” Store $U_i,d_i,u_i$; we will insert the actual $A_i^0$ in the final pass.

## Substitute the answer into the wrench law

Suppress the index for a moment. Insert $a=(u-U^{\mathsf T}A^0)/d$ into the subtree force:

$$
\begin{aligned}
F&=\mathcal I^A(A^0+Sa)+b^A\\
 &=\mathcal I^A A^0+U\frac{u-U^{\mathsf T}A^0}{d}+b^A\\
 &=\underbrace{\left(\mathcal I^A-\frac{UU^{\mathsf T}}{d}\right)}_{\mathcal I^r}A^0
   +b^A+U\frac ud.
\end{aligned}
$$

We have removed this joint's unknown acceleration. Substitute
$A_i^0=\operatorname{Ad}_{T_i}A_{\pi(i)}+\gamma_i$ and group the known terms:

$$
F_i=\mathcal I_i^r\operatorname{Ad}_{T_i}A_{\pi(i)}+b_i^r,
\quad
\mathcal I_i^r=\mathcal I_i^A-\frac{U_iU_i^{\mathsf T}}{d_i},
\quad
b_i^r=b_i^A+\mathcal I_i^r\gamma_i+U_i\frac{u_i}{d_i}.
$$

Every term in $b_i^r$ has a role: existing subtree bias, the force caused by the known acceleration
bias $\gamma_i$, and the effect of the applied hinge torque. The reduced inertia multiplies
$\gamma_i$ because the joint has already been allowed to respond.

Transform the wrench to the parent and collect its acceleration coefficient:

$$
\begin{aligned}
\mathcal I_{\pi(i)}^A&\mathrel{+}=
\operatorname{Ad}_{T_i}^{\mathsf T}\mathcal I_i^r\operatorname{Ad}_{T_i},\\
b_{\pi(i)}^A&\mathrel{+}=\operatorname{Ad}_{T_i}^{\mathsf T}b_i^r.
\end{aligned}
$$

The parent now has another affine law of exactly the same form. Contributions from different
children add, so branches require the same operation as chains.

## Why does eliminating a joint subtract inertia?

A locked elbow forces the second rod to follow the first. An elbow allowed to accelerate lets the
second rod turn in response, reducing the force its parent needs to impose. Algebraically,

$$
\mathcal I^rS=\mathcal I^AS-U\frac{U^{\mathsf T}S}{d}=U-U=0.
$$

The reduced law has removed sensitivity along the eliminated joint direction. The original link
still has mass. We have changed the relation between the remaining unknowns by accounting for the
joint's response. For valid nondegenerate hinges, $d>0$ and the reduced inertia is positive
semidefinite; it can have a zero direction because that direction was eliminated.

This also explains the difference from CRBA. CRBA locks descendant joints while collecting their
inertia. ABA accounts for their acceleration under the specified motor torques. In our example,
the base's locked inertia is $5/3$, while its elimination pivot is only $4/3$.

## Pass 1: find velocities and initialize the summaries

Start with each link's own inertia. Calculate $V_i$, $\gamma_i$, and its body bias wrench:

```python
--8<-- "docs/mathematics/code/robot.py:aba_prepare"
```

`IA` stores $\mathcal I_i^A$, `bias_force` stores $b_i^A$, and `gamma` stores $\gamma_i$.
Each inertia uses `.copy()` because we will add child contributions to it.

## Pass 2: eliminate children before parents

By the time the reversed loop reaches a link, all its children have reported their reduced laws.
Compute the hinge quantities, save them, eliminate that hinge, and report to its parent:

```python
--8<-- "docs/mathematics/code/robot.py:aba_eliminate"
```

`np.outer(U[i], U[i])` is $U_iU_i^{\mathsf T}$, a six-by-six matrix. The `+=` operations collect
all children. The root's parent is the fixed world, so it receives no stored update.

## Pass 3: recover accelerations from the known root

Gravity enters exactly as in RNEA: the fixed world's spatial acceleration is $[0;-g]$.
Its value now lets us calculate the first $A_i^0$, recover $a_i$, then form the full $A_i$ for
its children. Use the quantities saved in pass 2:

```python
--8<-- "docs/mathematics/code/robot.py:aba_recover"
```

These three code blocks are consecutive parts of one function in the [source](code/robot.py).
Every per-link calculation has fixed size, and each link is visited three times. Work therefore
grows linearly with the number of links.

## Follow the numbers on the two-link arm

Set $q=(0,\pi/2)$, $v=0$, and $\tau=0$. Both $\gamma_i$ and $b_i^A$ start at zero.
The backward pass gives the pivots $d_2=1/3$ and $d_1=4/3$, with $u_1=u_2=0$.
Gravity enters during recovery through the world acceleration, so a zero $u_i$ does not imply a
zero acceleration.

| Recovery step | Value |
| --- | --- |
| Base hinge: $U_1^{\mathsf T}A_1^0$ | $14.715$ |
| $a_1=(0-14.715)/(4/3)$ | $-11.03625$ rad/s² |
| Elbow hinge: $U_2^{\mathsf T}A_2^0$ | $-3.67875$ |
| $a_2=(0+3.67875)/(1/3)$ | $11.03625$ rad/s² |

The same accelerations came from the two scalar equations at the start. The six-component method
found the required pivots without ever building $M$.

```sh
python3 docs/mathematics/code/check_lessons.py aba
```

For several moving states, compare `aba(...)` with `forward_dynamics_dense(...)`. Then feed ABA's
acceleration into RNEA and check that it recovers the applied torque:

```python
acceleration = aba(model, q, speed, torque)
recovered_torque = rnea(model, q, speed, acceleration)
```

## Try it

At the running pose, apply torque $[0,1]$ with zero speeds. First solve the two scalar mass-matrix
equations by eliminating the elbow. Then compare with ABA. Which joint accelerations change?

??? success "Check your answer"

    The changes from the zero-torque release are $[-0.75,3.75]$ rad/s², so the new accelerations
    are $[-11.78625,14.78625]$. The base changes even though its motor torque is unchanged.
    The elbow pushes back through the first link, and the elimination accounts for that coupling.

Set all speeds and gravity to zero. The bias vanishes and ABA solves $Ma=\tau$.
This gives us an application of $M^{-1}$ to a vector, which is the bridge to ABA's derivatives.

[Next: carry a direction through RNEA and ABA →](jvp.md)
