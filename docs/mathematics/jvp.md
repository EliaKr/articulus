# 9. Carry a small change through the robot

**Build:** analytical directional derivatives of RNEA and ABA.

In [lesson 3](jacobians.md), a hand Jacobian predicted a position change. The dynamics functions
have more inputs and intermediate quantities, but the same idea applies. We will add a companion
variable for the change of every intermediate value, then carry those companions through the code.

## Start with a visible change of the arm

At $\boldsymbol{q}=(0,\pi/2)$, keep the first hinge fixed and turn the elbow a little farther counterclockwise.
The upright second rod leans left, so the hand begins moving left. Choose the input direction
$d\boldsymbol{q}=[0,1]$: one unit of elbow-angle change and no base-angle change.

![The original arm, the slightly rotated elbow, and the tangent prediction of the hand displacement](figures/jvp-tangent.svg)

From lesson 3, $\boldsymbol{J}d\boldsymbol{q}=[-1,0]$. This means one metre left per radian of elbow change **at this pose**.
For an actual change $\varepsilon=0.1$ radians, predict

$$
\boldsymbol{x}_{\mathrm{tip}}(\boldsymbol{q}+\varepsilon d\boldsymbol{q})
\approx [1,1]+0.1[-1,0]=[0.9,1].
$$

The exact position is $[1-\sin(0.1),\cos(0.1)]\approx[0.900167,0.995004]$.
The tangent prediction captures the initial motion; the downward change only appears at second
order. Halving the angle step reduces that leading prediction error by about a factor of four.

## A direction is different from a new state

Write `dq`, `dv`, and `da` for chosen directions in joint angle, speed, and acceleration. We want

$$
\delta\boldsymbol{\tau}=\left.\frac{d}{d\varepsilon}\right|_{\varepsilon=0}
\operatorname{RNEA}(\boldsymbol{q}+\varepsilon\,d\boldsymbol{q},\ \boldsymbol{v}+\varepsilon\,d\boldsymbol{v},\ \boldsymbol{a}+\varepsilon\,d\boldsymbol{a}).
$$

This output is the change **per unit of** $\varepsilon$. For a small finite perturbation,
$\boldsymbol{\tau}_{\mathrm{new}}\approx\boldsymbol{\tau}+\varepsilon\delta\boldsymbol{\tau}$. A **Jacobian-vector product**, or **JVP**,
computes that direction. In the hand example, it produced $[-1,0]$ from $d\boldsymbol{q}=[0,1]$.
We will do the same for torque and acceleration outputs, through all the intermediate calculations.

Think of a JVP as running a second set of values beside the original program. The ordinary values
say what the robot is doing. The companion values say how that answer begins changing along one
chosen direction. The direction can affect many joints at once.

| Assignment | Ordinary value | Direction companion |
| --- | --- | --- |
| Joint transform | $\operatorname{Ad}_{\boldsymbol{T}_i}$ | $\delta\operatorname{Ad}_{\boldsymbol{T}_i}$ |
| Body motion | $\boldsymbol{\mathcal{V}}_i$ | $\delta \boldsymbol{\mathcal{V}}_i$ |
| Body acceleration | $\boldsymbol{\mathcal{A}}_i$ | $\delta \boldsymbol{\mathcal{A}}_i$ |
| Subtree wrench | $\boldsymbol{\mathcal{F}}_i$ | $\delta \boldsymbol{\mathcal{F}}_i$ |
| Motor torque | $\tau_i$ | $\delta\tau_i$ |

Our teaching function returns the direction alone; Articulus's API also returns the original output.

## One differentiation rule does most of the work

If $z=xy$, changing both inputs gives

$$
(x+\varepsilon dx)(y+\varepsilon dy)
=xy+\varepsilon(dx\,y+x\,dy)+\varepsilon^2dx\,dy.
$$

Keep the first-order coefficient: $dz=dx\,y+x\,dy$. For example, at $x=2,y=4$, with directions
$dx=0.1,dy=-0.2$, the two contributions are $0.4$ and $-0.4$, so $dz=0$.
The inputs can change while their first-order output effects cancel.

For a transformed velocity there are likewise **two routes** into the output change:

$$
\delta(\operatorname{Ad}_{\boldsymbol{T}} \boldsymbol{\mathcal{V}})
=(\delta\operatorname{Ad}_{\boldsymbol{T}})\boldsymbol{\mathcal{V}}+\operatorname{Ad}_{\boldsymbol{T}}\delta \boldsymbol{\mathcal{V}}.
$$

```mermaid
flowchart LR
    Q[Change joint angle] --> D[Change the adjoint matrix]
    D --> G[Apply changed map to original velocity]
    V[Change parent velocity] --> M[Apply original map to changed velocity]
    G --> SUM[Add both contributions]
    M --> SUM
    SUM --> OUT[Child velocity direction]
```

The first route changes the geometry through which the original motion is viewed. The second
changes the motion passing through that geometry. Omitting either route can pass a test at rest
and fail when the parent is moving. Differentiating a sum adds its directions. Mass and inertia
stay fixed throughout this lesson.

## First find the change of a joint transform

Our parent-to-child transform contains $\boldsymbol{R}_z(q_i)^{\mathsf T}$. Increasing $q_i$ rotates the child's
axes positively, so a fixed parent vector appears to rotate negatively in those child axes.
Differentiating the sine and cosine entries gives

$$
\delta\operatorname{Ad}_{\boldsymbol{T}_i}=-[\boldsymbol{\mathcal{S}}]_\times\operatorname{Ad}_{\boldsymbol{T}_i}\,dq_i,
$$

where $[\boldsymbol{\mathcal{S}}]_\times$ is the $6\times 6$ spatial motion cross-product matrix of $\boldsymbol{\mathcal{S}}$ ([lesson 4](spatial.md)), so acting on any parent motion $\boldsymbol{\mathcal{V}}$ yields $(\delta\operatorname{Ad}_{\boldsymbol{T}_i})\boldsymbol{\mathcal{V}} = -\boldsymbol{\mathcal{S}}\times(\operatorname{Ad}_{\boldsymbol{T}_i}\boldsymbol{\mathcal{V}})\,dq_i$.

For a simple example, use coincident origins at $q_i=0$ and parent linear velocity along x. A positive
angle change gives a child linear-velocity direction along **negative y**. This is the moving-frame
sign discussed in lesson 4. The same rule handles the origin-shift blocks.

```python
--8<-- "docs/mathematics/code/robot.py:transform_direction"
```

Check this primitive by comparing with
`(transforms(model, q + eps*dq)[i] - transforms(model, q - eps*dq)[i]) / (2*eps)`.
In code, `Ad[i]` stores $\operatorname{Ad}_{\boldsymbol{T}_i}$ and `dot_Ad[i]` stores its chosen directional change;
`dot_` here names a direction companion, rather than a time derivative.

## Differentiate the forward walk

Apply the two-route rule to RNEA's velocity assignment:

$$
\delta \boldsymbol{\mathcal{V}}_i=(\delta\operatorname{Ad}_{\boldsymbol{T}_i})\boldsymbol{\mathcal{V}}_{\pi(i)}
+\operatorname{Ad}_{\boldsymbol{T}_i}\delta \boldsymbol{\mathcal{V}}_{\pi(i)}+\boldsymbol{\mathcal{S}}\,dv_i.
$$

The acceleration bias has two changing inputs too:

$$
\boldsymbol{\mathcal{C}}_i=\boldsymbol{\mathcal{V}}_i\times(\boldsymbol{\mathcal{S}}v_i),\qquad
\delta\boldsymbol{\mathcal{C}}_i=\delta \boldsymbol{\mathcal{V}}_i\times(\boldsymbol{\mathcal{S}}v_i)+\boldsymbol{\mathcal{V}}_i\times(\boldsymbol{\mathcal{S}}\,dv_i).
$$

The cross product is linear in each input, so it follows the same product rule. The rest is
addition and matrix multiplication:

$$
\delta \boldsymbol{\mathcal{A}}_i=(\delta\operatorname{Ad}_{\boldsymbol{T}_i})\boldsymbol{\mathcal{A}}_{\pi(i)}
+\operatorname{Ad}_{\boldsymbol{T}_i}\delta \boldsymbol{\mathcal{A}}_{\pi(i)}+\boldsymbol{\mathcal{S}}\,da_i+\delta\boldsymbol{\mathcal{C}}_i,
$$

$$
\delta \boldsymbol{\mathcal{F}}_i^{\mathrm{body}}=\boldsymbol{\mathcal{I}}_i\delta \boldsymbol{\mathcal{A}}_i+
\delta \boldsymbol{\mathcal{V}}_i\times^*(\boldsymbol{\mathcal{I}}_i\boldsymbol{\mathcal{V}}_i)+\boldsymbol{\mathcal{V}}_i\times^*(\boldsymbol{\mathcal{I}}_i\delta \boldsymbol{\mathcal{V}}_i).
$$

For the force bias, one term changes the motion that transports momentum, while the other changes
the momentum itself. The world velocity and gravity are constants, so their input directions are zero.

## Differentiate the backward walk too

RNEA transfers a subtree wrench with `Ad[i].T @ force[i]`. Its direction includes both a changing
wrench and a changing lever arm and orientation:

$$
\delta \boldsymbol{\mathcal{F}}_{\pi(i)}\mathrel{+}=
(\delta\operatorname{Ad}_{\boldsymbol{T}_i})^{\mathsf T}\boldsymbol{\mathcal{F}}_i
+\operatorname{Ad}_{\boldsymbol{T}_i}^{\mathsf T}\delta \boldsymbol{\mathcal{F}}_i,
\qquad \delta\tau_i=\boldsymbol{\mathcal{S}}^{\mathsf T}\delta \boldsymbol{\mathcal{F}}_i.
$$

Recall the force-transfer figure in lesson 4. A load can change a parent's torque either by becoming
stronger or by moving its line of action. These are the two terms above. At this stage $\boldsymbol{\mathcal{F}}_i$ includes
the entire subtree, so use the accumulated force, including descendants.

```python
--8<-- "docs/mathematics/code/robot.py:rnea_jvp"
```

The companions follow the same two walks as RNEA. Each per-link matrix remains six-by-six;
the algorithm carries one direction rather than a column for every possible input.

## Predict a torque change you can understand physically

For our arm at rest, the holding torques are

$$
\tau_1=9.81\left(\frac{3}{2}\cos q_1+\frac{1}{2}\cos(q_1+q_2)\right),
\qquad \tau_2=\frac{9.81}{2}\cos(q_1+q_2).
$$

Turning the elbow slightly past vertical moves its center of mass left. Both hinges therefore need
less positive holding torque. At $\boldsymbol{q}=(0,\pi/2)$ with $d\boldsymbol{q}=[0,1]$, differentiation gives

$$
\delta\boldsymbol{\tau}=[-4.905,-4.905].
$$

For a step of 0.01 radians, predict $\boldsymbol{\tau}_{\mathrm{new}}\approx[14.66595,-0.04905]$ N m.
The derivative follows this physical change of lever arm even though every speed and acceleration
is zero. A numerical difference of two complete RNEA evaluations is a useful independent check.

## Forward dynamics needs one extra solve

For ABA the acceleration is an output. Denote its original value by
$\boldsymbol{a}^*=\operatorname{ABA}(\boldsymbol{q},\boldsymbol{v},\boldsymbol{\tau})$. The inverse-dynamics identity says

$$
\operatorname{RNEA}(\boldsymbol{q},\boldsymbol{v},\boldsymbol{a}^*)=\boldsymbol{\tau}.
$$

If angles or speeds change while we momentarily keep $\boldsymbol{a}^*$ fixed, the required torque changes by
$\delta\boldsymbol{\tau}_0=\operatorname{RNEA\!\_JVP}(\boldsymbol{q},\boldsymbol{v},\boldsymbol{a}^*;d\boldsymbol{q},d\boldsymbol{v},0)$. Any leftover torque change must produce an
acceleration change through $\boldsymbol{M}$:

$$
\delta\boldsymbol{\tau}_0+\boldsymbol{M}\delta \boldsymbol{a}=d\boldsymbol{\tau},\qquad \boldsymbol{M}\delta \boldsymbol{a}=d\boldsymbol{\tau}-\delta\boldsymbol{\tau}_0.
$$

```mermaid
flowchart LR
    STATE[Angle and speed direction] --> R[RNEA JVP at the original ABA acceleration]
    R --> SUB[Subtract required torque change]
    TORQUE[Applied torque direction] --> SUB
    SUB --> SOLVE[Solve with the mass matrix using ABA factors]
    SOLVE --> RESULT[Acceleration direction]
```

This has a mechanical interpretation: first account for the extra torque the changed geometry and
speed would need, then accelerate with the torque left over. Run ABA at zero speed and zero gravity
to apply $\boldsymbol{M}^{-1}$:

```python
--8<-- "docs/mathematics/code/robot.py:mass_solve"

--8<-- "docs/mathematics/code/robot.py:aba_jvp"
```

The teaching `mass_solve` recomputes articulated factors. Articulus can reuse factors. Evaluate the
RNEA direction at $\boldsymbol{a}^*$; using zero acceleration would omit the change of $\boldsymbol{M}(\boldsymbol{q})\boldsymbol{a}^*$ with geometry.

```sh
python3 docs/mathematics/code/check_lessons.py jvp
```

```text
RNEA direction: [-4.905, -4.905]; ABA direction: [0, -1.839375]
```

Both use the elbow-angle direction $d\boldsymbol{q}=[0,1]$. RNEA prescribes zero acceleration; ABA lets the arm
fall under zero applied torque. They describe different motions and have different output directions.

## Try it

Compare the hand's tangent prediction at angle steps 0.1, 0.05, and 0.025. Then pick nonzero speeds
and random directions in all dynamics inputs, and compare `rnea_jvp` and `aba_jvp` with central differences.

??? success "Check your approach"

    The hand's leading position error falls by about four each time the step halves.
    For RNEA perturb `(q, speed, acceleration)` by `(eps*dq, eps*dv, eps*da)`.
    For ABA perturb torque by `eps*dtau` instead of acceleration.
    The complete checks exercise both algorithms on a planar arm and a 3D branching tree.

!!! tip "In Articulus"
    `articulus.rnea_jvp` and `articulus.aba_jvp` compute both the primal output and its directional derivative in one call, reusing ABA's articulated-body factors for the mass solve. See [JVPs: forward mode](../differentiation/index.md#jvp), [Tutorial 6](../tutorials/06-jvp-vjp.md), and the [C++ derivatives API](../reference/cpp/articulus/dynamics-derivatives.md).

[Next: differentiate a loss with respect to all the inputs →](vjp.md)
