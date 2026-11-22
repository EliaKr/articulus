# 4. Motion and force in 3D

**Build:** the small matrix operations that let one algorithm handle every link.

Our arm is flat, but a robot shoulder or a branching robot may move in three dimensions. We could
write new component equations for each mechanism. Instead, we will describe each link with the same
six numbers and reuse the same operations.

## Rotation moves points away from an axis

A 3D vector has x, y, and z components. An angular velocity vector points along the rotation axis;
its length is angular speed in radians per second. For example, $\omega=[0,0,1]$ means rotation
about z at one radian per second.

A point at displacement $r$ from that axis has velocity $\omega\times r$. The symbol $\times$
is the **cross product**. Its direction is perpendicular to both input vectors. For the example
$\omega=[0,0,1]$ and $r=[1,0,0]$, it gives $[0,1,0]$: a point to the right moves upward.

NumPy provides `np.cross(omega, r)`. We can also express a cross product as a matrix multiplication:

$$
[x]_\times=\begin{bmatrix}0&-x_z&x_y\\x_z&0&-x_x\\-x_y&x_x&0\end{bmatrix},
\qquad [x]_\times y=x\times y.
$$

```python
--8<-- "docs/mathematics/code/robot.py:skew"
```

The order matters: $x\times y=-y\times x$. This identity explains several minus signs below.

## A link has angular motion and linear motion

Collect the angular velocity and the velocity of a chosen origin into one vector:

$$
V=\begin{bmatrix}\omega\\\nu\end{bmatrix}.
$$

This is a **spatial motion vector**. Its first three entries are angular, and its last three are
linear. They have different units; grouping them does not make them interchangeable. Every component
must be expressed in the same axes, with the linear part referring to the named origin.

Similarly, collect a torque about that origin and a force into a **spatial force vector**, or wrench:

$$
F=\begin{bmatrix}n\\f\end{bmatrix}.
$$

We use the Greek letter $\nu$ (nu) for body linear velocity, reserving $v$ for joint speeds.

Their dot product $F^{\mathsf T}V=n^{\mathsf T}\omega+f^{\mathsf T}\nu$ is mechanical power.
This extends the work pairing from [lesson 3](jacobians.md).

## A transform acts differently on points and motions

A rigid transformation $T$ combines a rotation $R$ and an origin translation $r$:

$$
T=\begin{bmatrix}R&r\\0&1\end{bmatrix},\qquad x_B=Rx_A+r.
$$

Here $T=T_{B\leftarrow A}$ maps coordinates from frame A into frame B. The last row is a way of
packaging rotation and translation into a single four-by-four matrix; the point rule on the right
is all we need to implement it.

A motion has six components, so it needs a six-by-six action. This action is called the **adjoint**
of $T$, written $\operatorname{Ad}_T$, or $\operatorname{Ad}_{R,r}$ when we show its two ingredients:

$$
\operatorname{Ad}_{T}\begin{bmatrix}\omega\\\nu\end{bmatrix}
=\begin{bmatrix}R\omega\\R\nu+r\times(R\omega)\end{bmatrix},
\qquad
\operatorname{Ad}_T=\begin{bmatrix}R&0\\{}[r]_\times R&R\end{bmatrix}.
$$

It rotates both parts and changes the origin associated with the linear part. Every block is
three-by-three. The notation $\operatorname{Ad}$ names this action; its matrix is what our Python
function `adjoint` returns.

## Use the correct direction between parent and child

The model stores the **child-to-parent** pose: $R$ rotates child axes into parent axes, and $r$
is the child origin expressed in the parent frame. A point obeys $x_P=Rx_C+r$.
For the dynamics recursion we need the inverse direction:

$$
T_{C\leftarrow P}=\begin{bmatrix}E&-Er\\0&1\end{bmatrix},\qquad E=R^{\mathsf T}.
$$

Apply the adjoint of this inverse pose to parent motion:

$$
V_C=\operatorname{Ad}_{T_{C\leftarrow P}}V_P,
\qquad
\operatorname{Ad}_{T_{C\leftarrow P}}=\begin{bmatrix}E&0\\-E[r]_\times&E\end{bmatrix}.
$$

The lower part is $E(\nu_P+\omega_P\times r)$. This is the point-velocity rule we
started with: a parent rotating about z makes a child origin one metre along x move along y.
The inverse pose supplies the minus sign automatically.

## Move a force in the other direction

Let $F_C$ be a wrench at the child origin in child axes. Power must agree in either frame:

$$
F_C^{\mathsf T}\operatorname{Ad}_{T_{C\leftarrow P}}V_P
=\left(\operatorname{Ad}_{T_{C\leftarrow P}}^{\mathsf T}F_C\right)^{\mathsf T}V_P.
$$

Therefore the equivalent parent wrench is

$$
F_P=\operatorname{Ad}_{T_{C\leftarrow P}}^{\mathsf T}F_C,
\qquad f_P=Rf_C,\qquad n_P=Rn_C+r\times f_P.
$$

![The same upward load expressed at a child origin and at the parent origin, where it also has a turning moment](figures/wrench-transfer.svg)

An upward force of one newton at a child one metre to the right produces one newton-metre of
counterclockwise torque about the parent. Its force stays one newton. Changing the reference origin
adds a moment; it does not add another applied force. RNEA will use exactly this rule to collect
loads from children.

## Package a link's mass and inertia

At the center of mass, linear momentum is $m\nu$ and angular momentum is $I_C\omega$.
Here $I_C$ is a three-by-three rotational inertia matrix. For a link center at local position $c$,
the center velocity is $\nu+\omega\times c$, so its linear momentum is

$$
\mu=m(\nu-[c]_\times\omega).
$$

Angular momentum about the origin adds the moment of that linear momentum:
$\ell=I_C\omega+c\times\mu$. Substitute the expression for $\mu$ and collect the coefficients of
$\omega$ and $\nu$. The resulting six-by-six **spatial inertia** is

$$
\mathcal I=\begin{bmatrix}
I_C+m[c]_\times[c]_\times^{\mathsf T}&m[c]_\times\\
-m[c]_\times&mI_3
\end{bmatrix},\qquad
\begin{bmatrix}\ell\\\mu\end{bmatrix}=\mathcal I V.
$$

$I_3$ is the three-by-three identity matrix. Multiplying by it leaves a vector unchanged.
For our unit rod, $c=[1/2,0,0]$ and $I_C=\operatorname{diag}(0,1/12,1/12)$.
The zz entry of the upper-left block becomes $1/12+1/4=1/3$, recovering [lesson 1](first-robot.md).

## Cross products for motion and force

A final pair of operations describes how spatial quantities change with a moving frame. We use
the same notation as the [math document](../articulus_math.pdf): $V\times W$ for two motion vectors,
and $V\times^*F$ for a motion acting on a force.

Let $V=[\omega;\nu]$ and $W=[\eta;w]$. Their **motion cross product** is

$$
V\times W=\begin{bmatrix}\omega\times\eta\\\nu\times\eta+\omega\times w\end{bmatrix}.
$$

The cross products on the right are ordinary three-component operations. To understand the six-component
result, imagine a **tiny rigid displacement** with rotation $\varepsilon\omega$ and translation
$\varepsilon \nu$. Apply its adjoint to $W$ and keep the first-order change:

$$
\operatorname{Ad}_{T(\varepsilon)}W
=W+\varepsilon(V\times W)+O(\varepsilon^2).
$$

The notation $O(\varepsilon^2)$ groups terms that shrink at least quadratically with the step.
This gives a concrete interpretation: $V\times W$ is the change in a motion when its axes and
reference origin undergo that tiny transport.

![Three elementary spatial cross-product effects: rotate a linear motion, translate a rotation axis, and translate a force line](figures/spatial-cross.svg)

Read the first two panels one term at a time:

- **Pure rotation:** $V=[e_z;0]$ and $W=[0;e_x]$ give $V\times W=[0;e_y]$.
  A linear-motion arrow pointing along x begins turning toward y.
- **Pure translation:** $V=[0;e_y]$ and $W=[e_z;0]$ give $V\times W=[0;e_x]$.
  Transporting a rotation axis changes the linear part because the same rotation is now associated
  with a displaced origin. The term is $e_y\times e_z=e_x$.

Here $e_x,e_y,e_z$ are unit vectors along the three axes. Swapping $V$ and $W$ reverses the sign.

For a wrench $F=[n;f]$, the **dual (force) cross product** is

$$
V\times^*F=\begin{bmatrix}\omega\times n+\nu\times f\\\omega\times f\end{bmatrix}.
$$

The star identifies the force operation. Its three terms have the same geometric ingredients:
$\omega\times n$ rotates a torque arrow, $\omega\times f$ rotates a force arrow, and
$\nu\times f$ changes the moment as the force's line is translated.
In the third panel, transport a rightward force along positive y. Its moment about the original
origin changes clockwise: $e_y\times e_x=-e_z$.

More precisely, transporting a wrench by the same $T(\varepsilon)$ uses the inverse transpose:

$$
\operatorname{Ad}_{T(\varepsilon)}^{-\mathsf T}F
=F+\varepsilon(V\times^*F)+O(\varepsilon^2).
$$

A coordinate frame moving while a physical vector stays fixed uses the inverse displacement;
its component change has the opposite sign. Keeping track of which frame maps into which is why
we label every transform's direction.

The two operations satisfy the power-pairing identity

$$
(V\times W)^{\mathsf T}F=-W^{\mathsf T}(V\times^*F).
$$

For fixed $V$, both operations are linear in their second input, so we can implement them as
six-by-six matrices. Write $(V\times)$ for the matrix that maps $W$ to $V\times W$:

$$
(V\times)=\begin{bmatrix}[\omega]_\times&0\\{}[\nu]_\times&[\omega]_\times\end{bmatrix},
\qquad (V\times^*)=-(V\times)^{\mathsf T}.
$$

The negative transpose follows from the power-pairing identity. In Python, the functions return
these matrices; `@` applies them to a vector:

| Mathematics | Python |
| --- | --- |
| $V\times W$ | `motion_cross(V) @ W` |
| $V\times^*F$ | `force_cross(V) @ F` |

## Implement the reusable operations

```python
--8<-- "docs/mathematics/code/robot.py:spatial"
```

`np.block` assembles the displayed blocks. It is useful to print these matrices while learning;
the production library evaluates many of the same operations without constructing them.

```sh
python3 docs/mathematics/code/check_lessons.py spatial
```

## Try it

Use an identity rotation and a child origin at $[1,0,0]$. Transform parent motion
`[0, 0, 1, 0, 0, 0]`. Then transform a child wrench `[0, 0, 0, 0, 1, 0]` back to the parent.

??? success "Check your answer"

    Both results are `[0, 0, 1, 0, 1, 0]`, with different physical meanings. The motion has angular
    speed 1 about z and linear speed 1 along y. The wrench has torque 1 about z and force 1 along y.
    Check the scalar power identity using these input and output vectors.

[Next: store a complete robot in a few arrays →](model.md)
