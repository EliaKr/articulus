# 2. Where is the hand?

**Build:** a function that converts joint angles into the robot hand's position.

Attach a second one-metre rod to the end of the first. The first angle $q_1$ is measured from the
world's horizontal axis. The second angle $q_2$ is measured **relative to the first rod**.

![Two one-metre links at angles zero and ninety degrees](figures/learning-arm.svg)

We use a pair of numbers $[x,y]$ for a point's coordinates. For example, $[1,0]$ is one metre right
of the origin. In NumPy, `np.array([1.0, 0.0])` stores this pair as a **vector**.

## Locate the elbow first

A line of length $l$ at angle $q$ has horizontal component $l\cos q$ and vertical component
$l\sin q$. Thus the elbow is at

$$
\boldsymbol{x}_E=\begin{bmatrix}l_1\cos q_1\\l_1\sin q_1\end{bmatrix}.
$$

The second link's angle in the world is $q_1+q_2$. Start at the elbow and add the second link:

$$
\boldsymbol{x}_{\mathrm{tip}}=\begin{bmatrix}
l_1\cos q_1+l_2\cos(q_1+q_2)\\
l_1\sin q_1+l_2\sin(q_1+q_2)
\end{bmatrix}.
$$

The subscript “tip” names the hand. Every term is a length, so the result is a position in metres.

```python
--8<-- "docs/mathematics/code/robot.py:planar_fk"
```

With $\boldsymbol{q}=(0,\pi/2)$, the first rod points right and the second points up. Before running anything,
you should expect $\boldsymbol{x}_{\mathrm{tip}}=[1,1]$.

```sh
python3 docs/mathematics/code/check_lessons.py kinematics
```

```text
Tip at q = (0, pi/2): [1. 1.] m
```

## A rotation matrix packages the same calculation

A **matrix** is a rectangular array of numbers. Multiplying the following two-by-two matrix by a
vector rotates the vector counterclockwise through $q$:

$$
\boldsymbol{R}(q)=\begin{bmatrix}\cos q&-\sin q\\\sin q&\cos q\end{bmatrix}.
$$

For example, $\boldsymbol{R}(\pi/2)[1,0]^{\mathsf T}=[0,1]^{\mathsf T}$. The superscript $\mathsf{T}$ means
**transpose**: turn a row into a column, or swap a matrix's rows and columns. We write vectors as
columns in equations; a one-dimensional NumPy array works for the products used here.

In code, `R @ point` means matrix multiplication. `R * point` means entrywise multiplication and
would be a different operation. A transpose is `R.T`. Rotation back to the original axes uses `R.T`.

## Why introduce coordinate frames?

The second rod can describe its own tip as $[l_2,0]$, regardless of how the arm moves. Call those
its **local coordinates**. To express the same point in the world, rotate it and add the origin:

$$
\boldsymbol{x}_{\mathrm{world}}=\boldsymbol{x}_E+\boldsymbol{R}(q_1+q_2)\boldsymbol{x}_{\mathrm{local}}.
$$

A coordinate frame is just an origin and a choice of axes. Its **pose** is the position and rotation
of that frame. This lets us compose a long chain without writing a giant trigonometric expression:

```text
world pose of child = world pose of parent, followed by the child's joint placement and rotation
```

Our code later uses three-dimensional rotations with an unchanged z coordinate:

```python
--8<-- "docs/mathematics/code/robot.py:rotation"
```

`rotation_z` keeps the z coordinate unchanged. Its upper-left two-by-two block is the rotation
we just derived. Try multiplying it by `[1, 0, 0]` at a quarter turn.

## Try it

What should `planar_tip([pi/2, 0])` return? What about `planar_tip([pi/2, -pi/2])`?

??? success "Check your answer"

    The results are $[0,2]$ and $[1,1]$. In the second case the first link points up and the second
    points right. The second joint angle is relative: setting it to zero does not make link 2 horizontal.

!!! tip "In Articulus"
    `forward_kinematics` and `forward_frame_kinematics` compute all body and frame poses in one pass over the tree on scalar CPU, SIMD, and CUDA. See [Tutorial 3: Kinematics](../tutorials/03-kinematics.md) and the [C++ kinematics API](../reference/cpp/articulus/kinematics.md).

[Next: turn a small angle change into a hand displacement →](jacobians.md)
