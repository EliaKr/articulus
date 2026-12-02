# 4. Motion and force in 3D

**Build:** the small matrix operations that let one algorithm handle every link.

Our arm is flat, but a robot shoulder or a branching robot may move in three dimensions. We could
write new component equations for each mechanism. Instead, we will describe each link with the same
six numbers and reuse the same operations.

## Rotation moves points away from an axis

A 3D vector has x, y, and z components. An angular velocity vector points along the rotation axis;
its length is angular speed in radians per second. For example, $\boldsymbol{\omega}=[0,0,1]$ means rotation
about z at one radian per second.

A point at displacement $\boldsymbol{r}$ from that axis has velocity $\boldsymbol{\omega}\times \boldsymbol{r}$. The symbol $\times$
is the **cross product**. Its direction is perpendicular to both input vectors. For the example
$\boldsymbol{\omega}=[0,0,1]$ and $\boldsymbol{r}=[1,0,0]$, it gives $[0,1,0]$: a point to the right moves upward.

NumPy provides `np.cross(omega, r)`. We can also express a cross product as a matrix multiplication:

$$
[\boldsymbol{x}]_\times=\begin{bmatrix}0&-x_z&x_y\\x_z&0&-x_x\\-x_y&x_x&0\end{bmatrix},
\qquad [\boldsymbol{x}]_\times \boldsymbol{y}=\boldsymbol{x}\times \boldsymbol{y}.
$$

```python
--8<-- "docs/mathematics/code/robot.py:skew"
```

The order matters: $\boldsymbol{x}\times \boldsymbol{y}=-\boldsymbol{y}\times \boldsymbol{x}$. This identity explains several minus signs below.

## A link has angular motion and linear motion

Collect the angular velocity and the velocity of a chosen origin into one vector:

$$
\boldsymbol{\mathcal{V}}=\begin{bmatrix}\boldsymbol{\omega}\\\boldsymbol{\nu}\end{bmatrix}.
$$

This is a **spatial motion vector**. Its first three entries are angular, and its last three are
linear. They have different units; grouping them does not make them interchangeable. Every component
must be expressed in the same axes, with the linear part referring to the named origin.

Similarly, collect a torque about that origin and a force into a **spatial force vector**, or wrench:

$$
\boldsymbol{\mathcal{F}}=\begin{bmatrix}\boldsymbol{n}\\\boldsymbol{f}\end{bmatrix}.
$$

We use the Greek letter $\boldsymbol{\nu}$ (nu) for body linear velocity, reserving $\boldsymbol{v}$ for joint speeds.

Their dot product $\boldsymbol{\mathcal{F}}^{\mathsf T}\boldsymbol{\mathcal{V}}=\boldsymbol{n}^{\mathsf T}\boldsymbol{\omega}+\boldsymbol{f}^{\mathsf T}\boldsymbol{\nu}$ is mechanical power.
This extends the work pairing from [lesson 3](jacobians.md).

## A transform acts differently on points and motions

A rigid transformation $\boldsymbol{T}$ combines a rotation $\boldsymbol{R}$ and an origin translation $\boldsymbol{r}$:

$$
\boldsymbol{T}=\begin{bmatrix}\boldsymbol{R}&\boldsymbol{r}\\0&1\end{bmatrix},\qquad \boldsymbol{x}_B=\boldsymbol{R}\boldsymbol{x}_A+\boldsymbol{r}.
$$

Here $\boldsymbol{T}=\boldsymbol{T}_{B\leftarrow A}$ maps coordinates from frame A into frame B. The last row is a way of
packaging rotation and translation into a single four-by-four matrix; the point rule on the right
is all we need to implement it.

A motion has six components, so it needs a six-by-six action. This action is called the **adjoint**
of $\boldsymbol{T}$, written $\operatorname{Ad}_{\boldsymbol{T}}$, or $\operatorname{Ad}_{\boldsymbol{R},\boldsymbol{r}}$ when we show its two ingredients:

$$
\operatorname{Ad}_{\boldsymbol{T}}\begin{bmatrix}\boldsymbol{\omega}\\\boldsymbol{\nu}\end{bmatrix}
=\begin{bmatrix}\boldsymbol{R}\boldsymbol{\omega}\\\boldsymbol{R}\boldsymbol{\nu}+\boldsymbol{r}\times(\boldsymbol{R}\boldsymbol{\omega})\end{bmatrix},
\qquad
\operatorname{Ad}_{\boldsymbol{T}}=\begin{bmatrix}\boldsymbol{R}&0\\{}[\boldsymbol{r}]_\times \boldsymbol{R}&\boldsymbol{R}\end{bmatrix}.
$$

It rotates both parts and changes the origin associated with the linear part. Every block is
three-by-three. The notation $\operatorname{Ad}$ names this action; its matrix is what our Python
function `adjoint` returns.

## Use the correct direction between parent and child

The model stores the **child-to-parent** pose: $\boldsymbol{R}$ rotates child axes into parent axes, and $\boldsymbol{r}$
is the child origin expressed in the parent frame. A point obeys $\boldsymbol{x}_P=\boldsymbol{R}\boldsymbol{x}_C+\boldsymbol{r}$.
For the dynamics recursion we need the inverse direction:

$$
\boldsymbol{T}_{C\leftarrow P}=\begin{bmatrix}\boldsymbol{E}&-\boldsymbol{E}\boldsymbol{r}\\0&1\end{bmatrix},\qquad \boldsymbol{E}=\boldsymbol{R}^{\mathsf T}.
$$

Apply the adjoint of this inverse pose to parent motion:

$$
\boldsymbol{\mathcal{V}}_C=\operatorname{Ad}_{\boldsymbol{T}_{C\leftarrow P}}\boldsymbol{\mathcal{V}}_P,
\qquad
\operatorname{Ad}_{\boldsymbol{T}_{C\leftarrow P}}=\begin{bmatrix}\boldsymbol{E}&0\\-\boldsymbol{E}[\boldsymbol{r}]_\times&\boldsymbol{E}\end{bmatrix}.
$$

The lower part is $\boldsymbol{E}(\boldsymbol{\nu}_P+\boldsymbol{\omega}_P\times \boldsymbol{r})$. This is the point-velocity rule we
started with: a parent rotating about z makes a child origin one metre along x move along y.
The inverse pose supplies the minus sign automatically.

## Move a force in the other direction

Let $\boldsymbol{\mathcal{F}}_C$ be a wrench at the child origin in child axes. Power must agree in either frame:

$$
\boldsymbol{\mathcal{F}}_C^{\mathsf T}\operatorname{Ad}_{\boldsymbol{T}_{C\leftarrow P}}\boldsymbol{\mathcal{V}}_P
=\left(\operatorname{Ad}_{\boldsymbol{T}_{C\leftarrow P}}^{\mathsf T}\boldsymbol{\mathcal{F}}_C\right)^{\mathsf T}\boldsymbol{\mathcal{V}}_P.
$$

Therefore the equivalent parent wrench is

$$
\boldsymbol{\mathcal{F}}_P=\operatorname{Ad}_{\boldsymbol{T}_{C\leftarrow P}}^{\mathsf T}\boldsymbol{\mathcal{F}}_C,
\qquad \boldsymbol{f}_P=\boldsymbol{R}\boldsymbol{f}_C,\qquad \boldsymbol{n}_P=\boldsymbol{R}\boldsymbol{n}_C+\boldsymbol{r}\times \boldsymbol{f}_P.
$$

![The same upward load expressed at a child origin and at the parent origin, where it also has a turning moment](figures/wrench-transfer.svg)

An upward force of one newton at a child one metre to the right produces one newton-metre of
counterclockwise torque about the parent. Its force stays one newton. Changing the reference origin
adds a moment; it does not add another applied force. RNEA will use exactly this rule to collect
loads from children.

## Package a link's mass and inertia

At the center of mass, linear momentum is $m\boldsymbol{\nu}$ and angular momentum is $\boldsymbol{I}_C\boldsymbol{\omega}$.
Here $\boldsymbol{I}_C$ is a three-by-three rotational inertia matrix. For a link center at local position $\boldsymbol{c}$,
the center velocity is $\boldsymbol{\nu}+\boldsymbol{\omega}\times \boldsymbol{c}$, so its linear momentum is

$$
\boldsymbol{p}=m(\boldsymbol{\nu}-[\boldsymbol{c}]_\times\boldsymbol{\omega}).
$$

Angular momentum about the origin adds the moment of that linear momentum:
$\boldsymbol{\ell}=\boldsymbol{I}_C\boldsymbol{\omega}+\boldsymbol{c}\times\boldsymbol{p}$. Substitute the expression for $\boldsymbol{p}$ and collect the coefficients of
$\boldsymbol{\omega}$ and $\boldsymbol{\nu}$. The resulting six-by-six **spatial inertia** is

$$
\boldsymbol{\mathcal{I}}=\begin{bmatrix}
\boldsymbol{I}_C+m[\boldsymbol{c}]_\times[\boldsymbol{c}]_\times^{\mathsf T}&m[\boldsymbol{c}]_\times\\
-m[\boldsymbol{c}]_\times&m\boldsymbol{I}_3
\end{bmatrix},\qquad
\begin{bmatrix}\boldsymbol{\ell}\\\boldsymbol{p}\end{bmatrix}=\boldsymbol{\mathcal{I}} \boldsymbol{\mathcal{V}}.
$$

$\boldsymbol{I}_3$ is the three-by-three identity matrix. Multiplying by it leaves a vector unchanged.
For our unit rod, $\boldsymbol{c}=[1/2,0,0]$ and $\boldsymbol{I}_C=\operatorname{diag}(0,1/12,1/12)$.
The zz entry of the upper-left block becomes $1/12+1/4=1/3$, recovering [lesson 1](first-robot.md).

## Cross products for motion and force

A final pair of operations describes how spatial quantities change with a moving frame. We use
the same notation as the [math document](../articulus_math.pdf): $\boldsymbol{\mathcal{V}}\times \boldsymbol{\mathcal{W}}$ for two motion vectors,
and $\boldsymbol{\mathcal{V}}\times^*\boldsymbol{\mathcal{F}}$ for a motion acting on a force.

Let $\boldsymbol{\mathcal{V}}=[\boldsymbol{\omega};\boldsymbol{\nu}]$ and $\boldsymbol{\mathcal{W}}=[\boldsymbol{\eta};\boldsymbol{w}]$. Their **motion cross product** is

$$
\boldsymbol{\mathcal{V}}\times \boldsymbol{\mathcal{W}}=\begin{bmatrix}\boldsymbol{\omega}\times\boldsymbol{\eta}\\\boldsymbol{\nu}\times\boldsymbol{\eta}+\boldsymbol{\omega}\times \boldsymbol{w}\end{bmatrix}.
$$

The cross products on the right are ordinary three-component operations. To understand the six-component
result, imagine a **tiny rigid displacement** with rotation $\varepsilon\boldsymbol{\omega}$ and translation
$\varepsilon \boldsymbol{\nu}$. Apply its adjoint to $\boldsymbol{\mathcal{W}}$ and keep the first-order change:

$$
\operatorname{Ad}_{\boldsymbol{T}(\varepsilon)}\boldsymbol{\mathcal{W}}
=\boldsymbol{\mathcal{W}}+\varepsilon(\boldsymbol{\mathcal{V}}\times \boldsymbol{\mathcal{W}})+O(\varepsilon^2).
$$

The notation $O(\varepsilon^2)$ groups terms that shrink at least quadratically with the step.
Here $\boldsymbol{\mathcal{V}}$ generates the transport, and $\boldsymbol{\mathcal{W}}$ is the motion being transported.
Thus $\boldsymbol{\mathcal{V}}\times \boldsymbol{\mathcal{W}}$ is the first-order change in
$\boldsymbol{\mathcal{W}}$ per unit of $\varepsilon$ under that adjoint action. For a small step
$\varepsilon$, the change is approximately $\varepsilon(\boldsymbol{\mathcal{V}}\times \boldsymbol{\mathcal{W}})$.

![Three elementary spatial cross-product effects: rotate a linear motion, translate a rotation axis, and translate a force line](figures/spatial-cross.svg)

Read the first two panels one term at a time:

- **Pure rotation:** $\boldsymbol{\mathcal{V}}=[\boldsymbol{e}_z;0]$ and $\boldsymbol{\mathcal{W}}=[0;\boldsymbol{e}_x]$ give $\boldsymbol{\mathcal{V}}\times \boldsymbol{\mathcal{W}}=[0;\boldsymbol{e}_y]$.
  A linear-motion arrow pointing along x begins turning toward y.
- **Pure translation:** $\boldsymbol{\mathcal{V}}=[0;\boldsymbol{e}_y]$ and $\boldsymbol{\mathcal{W}}=[\boldsymbol{e}_z;0]$ give $\boldsymbol{\mathcal{V}}\times \boldsymbol{\mathcal{W}}=[0;\boldsymbol{e}_x]$.
  Transporting a rotation axis changes the linear part because the same rotation is now associated
  with a displaced origin. The term is $\boldsymbol{e}_y\times \boldsymbol{e}_z=\boldsymbol{e}_x$.

Here $\boldsymbol{e}_x,\boldsymbol{e}_y,\boldsymbol{e}_z$ are unit vectors along the three axes. Swapping $\boldsymbol{\mathcal{V}}$ and $\boldsymbol{\mathcal{W}}$ reverses the sign.

For a wrench $\boldsymbol{\mathcal{F}}=[\boldsymbol{n};\boldsymbol{f}]$, the **dual (force) cross product** is

$$
\boldsymbol{\mathcal{V}}\times^*\boldsymbol{\mathcal{F}}=\begin{bmatrix}\boldsymbol{\omega}\times \boldsymbol{n}+\boldsymbol{\nu}\times \boldsymbol{f}\\\boldsymbol{\omega}\times \boldsymbol{f}\end{bmatrix}.
$$

The star identifies the force operation. Its three terms have the same geometric ingredients:
$\boldsymbol{\omega}\times \boldsymbol{n}$ rotates a torque arrow, $\boldsymbol{\omega}\times \boldsymbol{f}$ rotates a force arrow, and
$\boldsymbol{\nu}\times \boldsymbol{f}$ changes the moment as the force's line is translated.
In the third panel, transport a rightward force along positive y. Its moment about the original
origin changes clockwise: $\boldsymbol{e}_y\times \boldsymbol{e}_x=-\boldsymbol{e}_z$.

More precisely, transporting a wrench by the same $\boldsymbol{T}(\varepsilon)$ uses the inverse transpose:

$$
\operatorname{Ad}_{\boldsymbol{T}(\varepsilon)}^{-\mathsf T}\boldsymbol{\mathcal{F}}
=\boldsymbol{\mathcal{F}}+\varepsilon(\boldsymbol{\mathcal{V}}\times^*\boldsymbol{\mathcal{F}})+O(\varepsilon^2).
$$

A coordinate frame moving while a physical vector stays fixed uses the inverse displacement;
its component change has the opposite sign. Keeping track of which frame maps into which is why
we label every transform's direction.

The two operations satisfy the power-pairing identity

$$
(\boldsymbol{\mathcal{V}}\times \boldsymbol{\mathcal{W}})^{\mathsf T}\boldsymbol{\mathcal{F}}=-\boldsymbol{\mathcal{W}}^{\mathsf T}(\boldsymbol{\mathcal{V}}\times^*\boldsymbol{\mathcal{F}}).
$$

For fixed $\boldsymbol{\mathcal{V}}$, both operations are linear in their second input, so we can implement them as
six-by-six matrices. Extending the 3D bracket notation $[\boldsymbol{x}]_\times$, write $[\boldsymbol{\mathcal{V}}]_\times$ for the matrix that maps $\boldsymbol{\mathcal{W}}$ to $\boldsymbol{\mathcal{V}}\times \boldsymbol{\mathcal{W}}$, and $[\boldsymbol{\mathcal{V}}]_{\times^*}$ for the matrix that maps $\boldsymbol{\mathcal{F}}$ to $\boldsymbol{\mathcal{V}}\times^*\boldsymbol{\mathcal{F}}$:

$$
[\boldsymbol{\mathcal{V}}]_\times=\begin{bmatrix}[\boldsymbol{\omega}]_\times&0\\{}[\boldsymbol{\nu}]_\times&[\boldsymbol{\omega}]_\times\end{bmatrix},
\qquad [\boldsymbol{\mathcal{V}}]_{\times^*}=-[\boldsymbol{\mathcal{V}}]_\times^{\mathsf T}.
$$

The negative transpose follows from the power-pairing identity. In Python, the functions return
these matrices; `@` applies them to a vector:

| Mathematics | Python |
| --- | --- |
| $[\boldsymbol{\mathcal{V}}]_\times\boldsymbol{\mathcal{W}} = \boldsymbol{\mathcal{V}}\times \boldsymbol{\mathcal{W}}$ | `motion_cross(V) @ W` |
| $[\boldsymbol{\mathcal{V}}]_{\times^*}\boldsymbol{\mathcal{F}} = \boldsymbol{\mathcal{V}}\times^*\boldsymbol{\mathcal{F}}$ | `force_cross(V) @ F` |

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

!!! tip "In Articulus"
    `SpatialMotion`, `SpatialForce`, `SpatialInertia`, and `SpatialTransform` implement these exact 6D operators without forming dense 6×6 matrices in hot loops. See [Frames and conventions](../concepts/frames.md) and the [C++ spatial algebra API](../reference/cpp/articulus/spatial.md).

[Next: store a complete robot in a few arrays →](model.md)
