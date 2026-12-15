# 10. Send a loss backward

**Build:** analytical reverse-mode derivatives of RNEA and ABA.

A JVP answers “what happens along this input direction?” Learning often asks another question:
“which inputs should change to reduce my loss?” A **vector-Jacobian product**, or **VJP**, sends
one weighting of the outputs backward to all the inputs.

## Begin with one multiplication

Let $z=xy$. We know $dz=y\,dx+x\,dy$. Suppose a loss changes by $\bar{z}\,dz$ when $z$ changes.
Substitute the expression for $dz$:

$$
\bar{z}\,dz=(y\bar{z})dx+(x\bar{z})dy.
$$

The coefficients tell us the input sensitivities: $\bar{x}=y\bar{z}$ and $\bar{y}=x\bar{z}$.
A bar denotes this coefficient, called a **cotangent**. If $x=2$, $y=4$, and $\bar{z}=3$,
the input cotangents are $12$ and $6$.

For a vector assignment $\boldsymbol{y}=\boldsymbol{A}\boldsymbol{x}$ with a fixed matrix,

$$
\bar{\boldsymbol{y}}^{\mathsf T}d\boldsymbol{y}=\bar{\boldsymbol{y}}^{\mathsf T}\boldsymbol{A}\,d\boldsymbol{x}
=(\boldsymbol{A}^{\mathsf T}\bar{\boldsymbol{y}})^{\mathsf T}d\boldsymbol{x},
\qquad \bar{\boldsymbol{x}}=\boldsymbol{A}^{\mathsf T}\bar{\boldsymbol{y}}.
$$

That is the transpose rule from hand forces in lesson 3, now applied to changes in a computation.
If an input feeds two later calculations, **add** both input cotangents.

## Follow two paths back to the same input

Now let $z=xy$ and $w=z+x$. Set $x=2$, $y=4$, so $z=8$ and $w=10$. Suppose the loss is $L=w$,
which supplies $\bar{w}=1$.

![A scalar computation and its reverse: the sensitivity of x has contributions through both multiplication and addition](figures/vjp-reverse.svg)

Reverse the addition first: it sends 1 to $z$ and 1 directly to $x$. Reverse $z=xy$ next: it sends
$y\bar{z}=4$ to $x$ and $x\bar{z}=2$ to $y$. The final result is

$$
\bar{x}=1+4=5,\qquad \bar{y}=2.
$$

Changing $x$ affects the loss twice, so the two sensitivities add. You can check directly that
$w=x(y+1)$ has derivatives $y+1$ and $x$. A robot computation has many shared paths of this kind:
an angle changes transforms, velocities, accelerations, and force transfers.

A cotangent is a numerical **weight on a possible change**, not a displacement of the robot.
The reverse pass asks how much each earlier value contributes to the chosen output measurement.

## See the transpose on the same two-link arm

At the running pose, recall the hand Jacobian

$$
\boldsymbol{J}=\begin{bmatrix}-1&-1\\1&0\end{bmatrix}.
$$

A JVP chooses an input direction $d\boldsymbol{q}$ and returns the corresponding hand direction. A VJP chooses
an output weighting $\bar{\boldsymbol{x}}_{\mathrm{tip}}$ and returns a sensitivity for every input angle:

![The same Jacobian sends an input direction forward, while its transpose sends an output weighting backward](figures/jvp-vjp.svg)

Choose $d\boldsymbol{q}=[0.2,-0.1]$ and $\bar{\boldsymbol{x}}_{\mathrm{tip}}=[0,-1]$. Then

$$
\delta \boldsymbol{x}_{\mathrm{tip}}=\boldsymbol{J}d\boldsymbol{q}=[-0.1,0.2],\qquad
\bar{\boldsymbol{q}}=\boldsymbol{J}^{\mathsf T}\bar{\boldsymbol{x}}_{\mathrm{tip}}=[-1,0].
$$

Both ways of measuring the scalar change agree:

$$
\bar{\boldsymbol{x}}_{\mathrm{tip}}^{\mathsf T}\delta \boldsymbol{x}_{\mathrm{tip}}=-0.2
=\bar{\boldsymbol{q}}^{\mathsf T}d\boldsymbol{q}.
$$

The output weighting selected only vertical motion. The returned angle sensitivities say that the
base angle changes this measurement, while the elbow angle has no first-order effect on it at this pose.
This is the same arithmetic as the force-to-torque map in lesson 3. For derivatives, the weights
can come from any differentiable loss and need not represent an actual physical force.

## A loss chooses the output seed

Suppose the desired hand position is $\boldsymbol{x}_*=[1,2]$, and

$$
L=\frac{1}{2}\|\boldsymbol{x}_{\mathrm{tip}}-\boldsymbol{x}_*\|^2.
$$

At $\boldsymbol{x}_{\mathrm{tip}}=[1,1]$, its output derivative is
$\bar{\boldsymbol{x}}_{\mathrm{tip}}=\boldsymbol{x}_{\mathrm{tip}}-\boldsymbol{x}_*=[0,-1]$. This gives exactly the seed used above.
The angle gradient $[-1,0]$ suggests increasing the base angle. With learning rate 0.1, try
$\boldsymbol{q}_{\mathrm{new}}=\boldsymbol{q}-0.1\bar{\boldsymbol{q}}$: the loss falls from 0.5 to about 0.415. The elbow has zero
first-order vertical effect here, so this gradient step leaves its angle unchanged.

For a desired torque $\boldsymbol{\tau}_*$, the same squared-error rule gives

$$
L=\frac{1}{2}\|\boldsymbol{\tau}-\boldsymbol{\tau}_*\|^2,\qquad \bar{\boldsymbol{\tau}}=\boldsymbol{\tau}-\boldsymbol{\tau}_*.
$$

Seed RNEA's output with `seed = torque - target`. Its pullback returns the loss sensitivities for
all input angles, speeds, and accelerations. One reverse pass handles this scalar loss even when
there are many input coordinates.

## Reverse RNEA's assignments in the right order

We first evaluate the original program and keep its intermediate values. Then reverse its operations:

| Original calculation | Original tree order | Reverse calculation | Reverse tree order |
| --- | --- | --- | --- |
| Velocity | Parent before child | Send velocity sensitivities back | Child before parent |
| Acceleration and body wrench | Parent before child | Send acceleration and local-force sensitivities back | Child before parent for acceleration |
| Subtree wrench accumulation | Child before parent | Distribute accumulated-force sensitivities | Parent before child |
| Torque projection | Per link | Seed each wrench | Per link |

Start at the bottom row and work upward. The direction of **sensitivities** follows the reversed
computation; it does not describe a new physical force acting on the mechanism.

## Step 1: reverse the force accumulation

First run the original forward calculations and collect subtree forces. Keep those values.
The complete [source function](code/robot.py) repeats the familiar RNEA preparation before the
following reverse steps.

```python
--8<-- "docs/mathematics/code/robot.py:vjp_primal"
```

The output equation $\tau_i=\boldsymbol{\mathcal{S}}^{\mathsf T}\boldsymbol{\mathcal{F}}_i$ seeds `f_bar[i] = S * seed[i]`.
For a transfer $\boldsymbol{\mathcal{F}}_{\pi(i)}\mathrel{+}=\operatorname{Ad}_{\boldsymbol{T}_i}^{\mathsf T}\boldsymbol{\mathcal{F}}_i$:

- The child force receives $\operatorname{Ad}_{\boldsymbol{T}_i}\bar{\boldsymbol{\mathcal{F}}}_{\pi(i)}$.
- Its angle receives the scalar $\bar{\boldsymbol{\mathcal{F}}}_{\pi(i)}^{\mathsf T}(\partial \operatorname{Ad}_{\boldsymbol{T}_i}/\partial q_i)^{\mathsf T}\boldsymbol{\mathcal{F}}_i$.

This is just the product rule paired with an output cotangent. Walk forward so the parent force
cotangent is complete before handing it to each child.

For the local force $\boldsymbol{\mathcal{F}}_i=\boldsymbol{\mathcal{I}}_i\boldsymbol{\mathcal{A}}_i+\boldsymbol{\mathcal{B}}(\boldsymbol{\mathcal{V}}_i)$, the acceleration cotangent is
$\boldsymbol{\mathcal{I}}_i^{\mathsf T}\bar{\boldsymbol{\mathcal{F}}}_i$. For the speed-dependent term
$\boldsymbol{\mathcal{B}}(\boldsymbol{\mathcal{V}})=\boldsymbol{\mathcal{V}}\times^*(\boldsymbol{\mathcal{I}} \boldsymbol{\mathcal{V}})$, we use a small local Jacobian:

```python
--8<-- "docs/mathematics/code/robot.py:local_bias_jacobian"
```

Each column differentiates $\boldsymbol{\mathcal{B}}$ along one of the six unit directions using the product rule.
This six-by-six matrix keeps the lesson readable. It stays fixed-size even for a large robot;
we are not constructing the robot's full derivative matrix.

```python
--8<-- "docs/mathematics/code/robot.py:vjp_force"
```

## Step 2: reverse acceleration and its velocity bias

From $\boldsymbol{\mathcal{A}}_i=\operatorname{Ad}_{\boldsymbol{T}_i}\boldsymbol{\mathcal{A}}_{\pi(i)}+\boldsymbol{\mathcal{S}} a_i+\boldsymbol{\mathcal{C}}_i$:

- Acceleration input: $\bar{a}_i\mathrel{+}=\boldsymbol{\mathcal{S}}^{\mathsf T}\bar{\boldsymbol{\mathcal{A}}}_i$.
- Parent acceleration: $\bar{\boldsymbol{\mathcal{A}}}_{\pi(i)}\mathrel{+}=\operatorname{Ad}_{\boldsymbol{T}_i}^{\mathsf T}\bar{\boldsymbol{\mathcal{A}}}_i$.
- Angle: $\bar{q}_i\mathrel{+}=\bar{\boldsymbol{\mathcal{A}}}_i^{\mathsf T}(\partial \operatorname{Ad}_{\boldsymbol{T}_i}/\partial q_i)\boldsymbol{\mathcal{A}}_{\pi(i)}$.

We must also reverse $\boldsymbol{\mathcal{C}}_i=\boldsymbol{\mathcal{V}}_i\times(\boldsymbol{\mathcal{S}} v_i)$. Its differential from lesson 9 is

$$
\delta \boldsymbol{\mathcal{C}}_i=\delta \boldsymbol{\mathcal{V}}_i\times(\boldsymbol{\mathcal{S}} v_i)+\boldsymbol{\mathcal{V}}_i\times(\boldsymbol{\mathcal{S}}\,dv_i).
$$

The first term equals $-(\boldsymbol{\mathcal{S}} v_i)\times\delta \boldsymbol{\mathcal{V}}_i$, since a cross product reverses
sign when we swap its operands. Transposing those two local maps gives the final two lines here:

```python
--8<-- "docs/mathematics/code/robot.py:vjp_acceleration"
```

This walk goes from children to parents. Keep its velocity contributions until the next step.

## Step 3: reverse velocity last

Now reverse $\boldsymbol{\mathcal{V}}_i=\operatorname{Ad}_{\boldsymbol{T}_i}\boldsymbol{\mathcal{V}}_{\pi(i)}+\boldsymbol{\mathcal{S}} v_i$. All paths through force and acceleration have already contributed
to `v_bar`, so this final backward walk can return the remaining input cotangents:

```python
--8<-- "docs/mathematics/code/robot.py:vjp_velocity"
```

Reversing velocity too early would miss the paths that pass through acceleration's bias.

## A powerful check: match the JVP and VJP pairings

For any direction and any output seed $\bar{\boldsymbol{\tau}}$ (`seed` in code), the two calculations must satisfy

$$
\bar{\boldsymbol{\tau}}^{\mathsf T}\delta\boldsymbol{\tau}
=\bar{\boldsymbol{q}}^{\mathsf T}d\boldsymbol{q}+\bar{\boldsymbol{v}}^{\mathsf T}d\boldsymbol{v}+\bar{\boldsymbol{a}}^{\mathsf T}d\boldsymbol{a}.
$$

This is what “transpose” means operationally. It checks the reverse logic without a finite-difference
step. Also check against finite differences: two incorrect implementations could still be each
other's transpose.

## ABA's pullback is a solve followed by RNEA's pullback

Lesson 9 gave $\boldsymbol{M}\delta \boldsymbol{a}=d\boldsymbol{\tau}-\delta\boldsymbol{\tau}_0$. For an acceleration-output seed $\bar{\boldsymbol{a}}$, solve $\boldsymbol{M}\boldsymbol{z}=\bar{\boldsymbol{a}}$.
Because $\boldsymbol{M}$ is symmetric,

$$
\bar{\boldsymbol{a}}^{\mathsf T}\delta \boldsymbol{a}=\boldsymbol{z}^{\mathsf T}d\boldsymbol{\tau}-\boldsymbol{z}^{\mathsf T}\delta\boldsymbol{\tau}_0.
$$

Read off the coefficients. The torque cotangent is $\boldsymbol{z}$. The angle and speed cotangents are the
**negatives** of RNEA's pullback seeded with $\boldsymbol{z}$, evaluated at ABA's own acceleration. That is the
following function, using the `mass_solve` helper from [lesson 9](jvp.md):

```python
--8<-- "docs/mathematics/code/robot.py:aba_vjp"
```

```sh
python3 docs/mathematics/code/check_lessons.py vjp
```

```text
ABA pullback: q_bar = [14.715, -1.839375], torque_bar = [-0.75, 3.75]
```

This example seeds only the second acceleration, `seed = [0, 1]`. Its `q_bar[1]` agrees with the
second output of the angle-direction example in lesson 9, as the pairing predicts.

## Try it

Choose a desired acceleration and loss $L=\tfrac{1}{2}\|\boldsymbol{a}-\boldsymbol{a}_*\|^2$. What output seed should ABA receive?
After calculating the input cotangents, how would you improve the torques?

??? success "Check your answer"

    Use `acceleration_bar = acceleration - target_acceleration`. For a small positive learning
    rate `eta`, try `new_torque = torque - eta * torque_bar`. Recompute the loss to check that the
    step improves it. A large step may overshoot because the derivative describes local behavior.

!!! tip "In Articulus"
    `articulus.rnea_vjp` and `articulus.aba_vjp` return the primal output and every input cotangent in one pass, and power the backward passes of `articulus.torch`. See [VJPs: reverse mode](../differentiation/index.md#vjp), [Tutorial 6](../tutorials/06-jvp-vjp.md), and the [C++ derivatives API](../reference/cpp/articulus/dynamics-derivatives.md).

[Next: use these pullbacks through an entire simulation →](simulation-and-learning.md)
