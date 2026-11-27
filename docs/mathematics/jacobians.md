# 3. Small changes and the Jacobian

**Build:** a function that predicts how a small joint motion changes the hand position.

Suppose the hand is a little too far right. Which angle should change? Forward kinematics gives a
position for chosen angles; it does not directly tell us how to choose a correction. A derivative does.

## A derivative is a local conversion factor

For a function of one number, its derivative is the output change per tiny input change:

$$
f'(q)\approx\frac{f(q+\varepsilon)-f(q)}{\varepsilon}.
$$

The derivative is the limit as the nonzero change $\varepsilon$ approaches zero. We use two facts:

$$
\frac{d}{dq}\sin q=\cos q,\qquad \frac{d}{dq}\cos q=-\sin q.
$$

So if $x=\cos q$, then a small change $\delta q$ causes $\delta x\approx-\sin q\,\delta q$.
The symbol $\delta$ means a chosen small change. This is a prediction near the current angle,
not a formula for a large motion.

## Put four conversion factors into one array

With several inputs, differentiating with respect to one input holds the others fixed; this is
called a **partial derivative**. The hand has two coordinates and we have two joint angles. Differentiate each coordinate with
respect to each angle. The resulting two-by-two matrix is the **Jacobian**, $\boldsymbol{J}$:

$$
\boldsymbol{J}=\begin{bmatrix}
-l_1\sin q_1-l_2\sin(q_1+q_2)&-l_2\sin(q_1+q_2)\\
l_1\cos q_1+l_2\cos(q_1+q_2)&l_2\cos(q_1+q_2)
\end{bmatrix}.
$$

Each entry measures metres of hand displacement per radian of joint motion. Column 1 describes moving joint 1 alone. Column 2 describes moving joint 2 alone. Adding their
contributions gives

$$
\delta \boldsymbol{x}_{\mathrm{tip}}\approx \boldsymbol{J}\delta \boldsymbol{q}.
$$

The same map converts joint speeds to hand velocity: $\dot{\boldsymbol{x}}_{\mathrm{tip}}=\boldsymbol{J}\boldsymbol{v}$. Here a dot means a time
rate of change, and $\boldsymbol{v}=[v_1,v_2]$ contains the two angular speeds.

```python
--8<-- "docs/mathematics/code/robot.py:planar_jacobian"
```

At our usual pose, $\boldsymbol{q}=(0,\pi/2)$:

$$
\boldsymbol{J}=\begin{bmatrix}-1&-1\\1&0\end{bmatrix}.
$$

Moving joint 1 moves the hand left and up; moving joint 2 moves it left. For direction
$\delta \boldsymbol{q}=[0.2,-0.1]$, $\boldsymbol{J}\delta \boldsymbol{q}=[-0.1,0.2]$.

## Check a derivative without trusting its formula

Use a central difference with a small step, such as `eps = 1e-6`:

```python
predicted = planar_jacobian(q) @ direction
measured = (planar_tip(q + eps * direction)
            - planar_tip(q - eps * direction)) / (2 * eps)
```

`direction` specifies a direction; `eps` scales it to a tiny perturbation. Compare the two vectors.
Try several `eps` values: an extremely small step eventually loses accuracy through subtraction
of nearly equal floating-point numbers.

## A transpose sends a force back to the motors

A hand force $\boldsymbol{f}$ does work $\boldsymbol{f}^{\mathsf T}\delta \boldsymbol{x}_{\mathrm{tip}}$ over a small hand displacement.
The motor torques do work $\boldsymbol{\tau}^{\mathsf T}\delta \boldsymbol{q}$. If they describe the same applied load,
substitute $\delta \boldsymbol{x}_{\mathrm{tip}}=\boldsymbol{J}\delta \boldsymbol{q}$:

$$
\boldsymbol{f}^{\mathsf T}\boldsymbol{J}\delta \boldsymbol{q}=(\boldsymbol{J}^{\mathsf T}\boldsymbol{f})^{\mathsf T}\delta \boldsymbol{q},
\qquad \boldsymbol{\tau}_{\mathrm{applied}}=\boldsymbol{J}^{\mathsf T}\boldsymbol{f}.
$$

This is why a Jacobian transpose appears in robot control. The equality must hold for every small
joint displacement. At our example pose, a downward one-newton force $\boldsymbol{f}=[0,-1]$ gives
$\boldsymbol{J}^{\mathsf T}\boldsymbol{f}=[-1,0]$ N m. To **hold against** that external force, the motors supply the opposite
additional torques, $[1,0]$.

```sh
python3 docs/mathematics/code/check_lessons.py jacobians
```

## Try it

Use $\boldsymbol{f}=[1,0]$. What are the applied joint torques? Verify that `f @ (J @ direction)` equals
`(J.T @ f) @ direction` for a direction of your choice.

??? success "Check your answer"

    The torques are $[-1,-1]$. Both joints can turn the hand left at this pose, so a force to the right
    opposes both positive joint motions. The two work calculations agree up to rounding.

In [lesson 9](jvp.md), we will carry a direction through a whole algorithm without first constructing
its Jacobian. In [lesson 10](vjp.md), the transpose idea will let us send a loss backward.

!!! tip "In Articulus"
    `frame_jacobian` and `body_jacobian` assemble 6×`nv` spatial Jacobians in `LOCAL`, `LOCAL_WORLD_ALIGNED`, or `WORLD` coordinates, and `contact_jacobian_transpose_matvec` applies $\boldsymbol{J}_c^{\mathsf T}\boldsymbol{\lambda}$ without forming $\boldsymbol{J}_c$. See [Tutorial 3](../tutorials/03-kinematics.md) and the [C++ kinematics API](../reference/cpp/articulus/kinematics.md).

[Next: express motion and force in three dimensions →](spatial.md)
