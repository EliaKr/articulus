# 10. Send a loss backward

**Build:** analytical reverse-mode derivatives of RNEA and ABA.

A JVP answers “what happens along this input direction?” Learning often asks another question:
“which inputs should change to reduce my loss?” A **vector-Jacobian product**, or **VJP**, sends
one weighting of the outputs backward to all the inputs.

## Begin with one multiplication

Let $z=xy$. We know $dz=y\,dx+x\,dy$. Suppose a loss changes by $\bar z\,dz$ when $z$ changes.
Substitute the expression for $dz$:

$$
\bar z\,dz=(y\bar z)dx+(x\bar z)dy.
$$

The coefficients tell us the input sensitivities: $\bar x=y\bar z$ and $\bar y=x\bar z$.
A bar denotes this coefficient, called a **cotangent**. If $x=2$, $y=4$, and $\bar z=3$,
the input cotangents are $12$ and $6$.

For a vector assignment $y=Ax$ with a fixed matrix,

$$
\bar y^{\mathsf T}dy=\bar y^{\mathsf T}A\,dx
=(A^{\mathsf T}\bar y)^{\mathsf T}dx,
\qquad \bar x=A^{\mathsf T}\bar y.
$$

That is the transpose rule from hand forces in lesson 3, now applied to changes in a computation.
If an input feeds two later calculations, **add** both input cotangents.

## Follow two paths back to the same input

Now let $z=xy$ and $w=z+x$. Set $x=2$, $y=4$, so $z=8$ and $w=10$. Suppose the loss is $L=w$,
which supplies $\bar w=1$.

![A scalar computation and its reverse: the sensitivity of x has contributions through both multiplication and addition](figures/vjp-reverse.svg)

Reverse the addition first: it sends 1 to $z$ and 1 directly to $x$. Reverse $z=xy$ next: it sends
$y\bar z=4$ to $x$ and $x\bar z=2$ to $y$. The final result is

$$
\bar x=1+4=5,\qquad \bar y=2.
$$

Changing $x$ affects the loss twice, so the two sensitivities add. You can check directly that
$w=x(y+1)$ has derivatives $y+1$ and $x$. A robot computation has many shared paths of this kind:
an angle changes transforms, velocities, accelerations, and force transfers.

A cotangent is a numerical **weight on a possible change**, not a displacement of the robot.
The reverse pass asks how much each earlier value contributes to the chosen output measurement.

## See the transpose on the same two-link arm

At the running pose, recall the hand Jacobian

$$
J=\begin{bmatrix}-1&-1\\1&0\end{bmatrix}.
$$

A JVP chooses an input direction $dq$ and returns the corresponding hand direction. A VJP chooses
an output weighting $\bar x_{\mathrm{tip}}$ and returns a sensitivity for every input angle:

![The same Jacobian sends an input direction forward, while its transpose sends an output weighting backward](figures/jvp-vjp.svg)

Choose $dq=[0.2,-0.1]$ and $\bar x_{\mathrm{tip}}=[0,-1]$. Then

$$
\delta x_{\mathrm{tip}}=Jdq=[-0.1,0.2],\qquad
\bar q=J^{\mathsf T}\bar x_{\mathrm{tip}}=[-1,0].
$$

Both ways of measuring the scalar change agree:

$$
\bar x_{\mathrm{tip}}^{\mathsf T}\delta x_{\mathrm{tip}}=-0.2
=\bar q^{\mathsf T}dq.
$$

The output weighting selected only vertical motion. The returned angle sensitivities say that the
base angle changes this measurement, while the elbow angle has no first-order effect on it at this pose.
This is the same arithmetic as the force-to-torque map in lesson 3. For derivatives, the weights
can come from any differentiable loss and need not represent an actual physical force.

## A loss chooses the output seed

Suppose the desired hand position is $x_*=[1,2]$, and

$$
L=\frac12\|x_{\mathrm{tip}}-x_*\|^2.
$$

At $x_{\mathrm{tip}}=[1,1]$, its output derivative is
$\bar x_{\mathrm{tip}}=x_{\mathrm{tip}}-x_*=[0,-1]$. This gives exactly the seed used above.
The angle gradient $[-1,0]$ suggests increasing the base angle. With learning rate 0.1, try
$q_{\mathrm{new}}=q-0.1\bar q$: the loss falls from 0.5 to about 0.415. The elbow has zero
first-order vertical effect here, so this gradient step leaves its angle unchanged.

For a desired torque $\tau_*$, the same squared-error rule gives

$$
L=\frac12\|\tau-\tau_*\|^2,\qquad \bar\tau=\tau-\tau_*.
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

The output equation $\tau_i=S^{\mathsf T}F_i$ seeds `f_bar[i] = S * seed[i]`.
For a transfer $F_{\pi(i)}\mathrel{+}=\operatorname{Ad}_{T_i}^{\mathsf T}F_i$:

- The child force receives $\operatorname{Ad}_{T_i}\bar F_{\pi(i)}$.
- Its angle receives the scalar $\bar F_{\pi(i)}^{\mathsf T}(\partial \operatorname{Ad}_{T_i}/\partial q_i)^{\mathsf T}F_i$.

This is just the product rule paired with an output cotangent. Walk forward so the parent force
cotangent is complete before handing it to each child.

For the local force $F_i=\mathcal I_iA_i+b(V_i)$, the acceleration cotangent is
$\mathcal I_i^{\mathsf T}\bar F_i$. For the speed-dependent term
$b(V)=V\times^*(\mathcal I V)$, we use a small local Jacobian:

```python
--8<-- "docs/mathematics/code/robot.py:local_bias_jacobian"
```

Each column differentiates $b$ along one of the six unit directions using the product rule.
This six-by-six matrix keeps the lesson readable. It stays fixed-size even for a large robot;
we are not constructing the robot's full derivative matrix.

```python
--8<-- "docs/mathematics/code/robot.py:vjp_force"
```

## Step 2: reverse acceleration and its velocity bias

From $A_i=\operatorname{Ad}_{T_i}A_{\pi(i)}+S a_i+\gamma_i$:

- Acceleration input: $\bar a_i\mathrel{+}=S^{\mathsf T}\bar A_i$.
- Parent acceleration: $\bar A_{\pi(i)}\mathrel{+}=\operatorname{Ad}_{T_i}^{\mathsf T}\bar A_i$.
- Angle: $\bar q_i\mathrel{+}=\bar A_i^{\mathsf T}(\partial \operatorname{Ad}_{T_i}/\partial q_i)A_{\pi(i)}$.

We must also reverse $\gamma_i=V_i\times(S v_i)$. Its differential from lesson 9 is

$$
\delta \gamma_i=\delta V_i\times(S v_i)+V_i\times(S\,dv_i).
$$

The first term equals $-(S v_i)\times\delta V_i$, since a cross product reverses
sign when we swap its operands. Transposing those two local maps gives the final two lines here:

```python
--8<-- "docs/mathematics/code/robot.py:vjp_acceleration"
```

This walk goes from children to parents. Keep its velocity contributions until the next step.

## Step 3: reverse velocity last

Now reverse $V_i=\operatorname{Ad}_{T_i}V_{\pi(i)}+S v_i$. All paths through force and acceleration have already contributed
to `v_bar`, so this final backward walk can return the remaining input cotangents:

```python
--8<-- "docs/mathematics/code/robot.py:vjp_velocity"
```

Reversing velocity too early would miss the paths that pass through acceleration's bias.

## A powerful check: match the JVP and VJP pairings

For any direction and any output seed, the two calculations must satisfy

$$
\mathrm{seed}^{\mathsf T}\delta\tau
=\bar q^{\mathsf T}dq+\bar v^{\mathsf T}dv+\bar a^{\mathsf T}da.
$$

This is what “transpose” means operationally. It checks the reverse logic without a finite-difference
step. Also check against finite differences: two incorrect implementations could still be each
other's transpose.

## ABA's pullback is a solve followed by RNEA's pullback

Lesson 9 gave $M\delta a=d\tau-g$. For an acceleration-output seed $\bar a$, solve $Mz=\bar a$.
Because $M$ is symmetric,

$$
\bar a^{\mathsf T}\delta a=z^{\mathsf T}d\tau-z^{\mathsf T}g.
$$

Read off the coefficients. The torque cotangent is $z$. The angle and speed cotangents are the
**negatives** of RNEA's pullback seeded with $z$, evaluated at ABA's own acceleration. That is the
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

Choose a desired acceleration and loss $L=\tfrac12\|a-a_*\|^2$. What output seed should ABA receive?
After calculating the input cotangents, how would you improve the torques?

??? success "Check your answer"

    Use `acceleration_bar = acceleration - target_acceleration`. For a small positive learning
    rate `eta`, try `new_torque = torque - eta * torque_bar`. Recompute the loss to check that the
    step improves it. A large step may overshoot because the derivative describes local behavior.

[Next: use these pullbacks through an entire simulation →](simulation-and-learning.md)
