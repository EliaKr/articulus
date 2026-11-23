# 6. Calculate the motor torques

**Build:** inverse dynamics for the whole robot, using two tree walks.

You choose each hinge's angle, speed, and acceleration. We want the motor torques that produce that
motion. For one link this was $\tau=Ia+mg(l/2)\cos q$. For many links, every parent must also carry
its children. We will account for that by collecting forces from the leaves back to the base.

This algorithm is called the **recursive Newton–Euler algorithm**, or **RNEA**. “Recursive” here
means using parent/child relations; ordinary loops are enough to implement it.

![RNEA sends motion from parents to children, computes body wrenches, then accumulates subtree wrenches toward the root](figures/rnea-passes.svg)

## First walk: find each link's motion

Let $\pi(i)$ be link $i$'s parent and $T_i=T_{i\leftarrow\pi(i)}$. Use $\operatorname{Ad}_{T_i}$ from [lesson 5](model.md) to express the parent's motion at
the child's origin and in the child's axes. Then add the child's own hinge motion:

$$
V_i=\operatorname{Ad}_{T_i}V_{\pi(i)}+S v_i.
$$

Uppercase $V_i$ is the six-component body velocity. Lowercase $v_i$ is the one-number hinge speed.
A root link's parent velocity is zero.

The analogous acceleration rule is

$$
A_i=\operatorname{Ad}_{T_i}A_{\pi(i)}+S a_i+\gamma_i,\qquad \gamma_i=V_i\times(S v_i).
$$

Why the extra term $\gamma_i$? The parent's contribution is being viewed from axes that turn as the
child joint moves. Differentiating a transformed velocity therefore also differentiates the
transform. That contribution, after collecting terms, is the displayed cross product. If all speeds
are zero, $\gamma_i$ is zero; it is the speed-dependent part of the acceleration recursion.

??? info "Derive the extra acceleration term"

    Temporarily omit gravity. Write the joint motion as $V_J=S v_i$ and differentiate
    $V_i=\operatorname{Ad}_{T_i}V_{\pi(i)}+V_J$. Differentiating the hinge rotation gives
    $\frac{d}{dt}\operatorname{Ad}_{T_i}=-(V_J\times)\operatorname{Ad}_{T_i}$. Therefore

    $$
    A_i=\operatorname{Ad}_{T_i}A_{\pi(i)}+S a_i-V_J\times(\operatorname{Ad}_{T_i}V_{\pi(i)}).
    $$

    Swapping the operands of a motion cross product reverses its sign, so the last term equals
    $(\operatorname{Ad}_{T_i}V_{\pi(i)})\times V_J$. Substitute $\operatorname{Ad}_{T_i}V_{\pi(i)}=V_i-V_J$ and use
    $V_J\times V_J=0$. The result is $V_i\times V_J=\gamma_i$.
    In [lesson 9](jvp.md), we will use the same rotation derivative for an arbitrary angle direction.

These are **spatial** accelerations. With gravity set to zero, the ordinary acceleration of a body
origin is `A[3:] + np.cross(V[:3], V[3:])`. The extra term accounts for differentiating a velocity
expressed in rotating axes. Our dynamics code will consistently use the spatial form.

## Include gravity once, at the root

A downward gravity vector is `[0, -9.81, 0]`. The equations can account for it by assigning the fixed
world a fictitious upward linear acceleration:

$$
A_{\mathrm{world}}=[0,0,0,-g_x,-g_y,-g_z]^{\mathsf T}.
$$

Transforming this through the tree gives every body its correct gravity contribution. A held robot
then requires force to resist that acceleration. This is a computational device; the fixed world
is not physically accelerating. Do not add the weight forces a second time.

## Calculate the force each link needs

Momentum is spatial inertia times velocity: $H_i=\mathcal I_iV_i$. Newton's laws in these moving
coordinates give the body's required wrench:

$$
F_i^{\mathrm{body}}=\mathcal I_iA_i+V_i\times^*(\mathcal I_iV_i).
$$

The first term supplies acceleration. The second accounts for momentum viewed at a moving origin
and in rotating axes, using the force operation from [lesson 4](spatial.md). It vanishes at rest.
For zero speed, this reduces to the familiar inertia-times-acceleration rule.

This is still only the force for the link's own mass. Next we must add its children.

![A child force carries both its force and its lever-arm moment to the parent](figures/wrench-transfer.svg)

## Second walk: collect the subtree forces

Start at the last link and walk backward. By the time we reach link $i$, all its children's forces
have been added to its body force. Call the result $F_i$.

1. Extract the hinge torque: $\tau_i=S^{\mathsf T}F_i$.
2. Transform the whole wrench to the parent's origin and add it:
   $F_{\pi(i)}\mathrel{+}=\operatorname{Ad}_{T_i}^{\mathsf T}F_i$.

The symbol $\mathrel{+}=$ means accumulate rather than replace. A parent with two children must
receive both contributions. We do not transfer a root link's force into an array entry for `-1`.

```mermaid
flowchart LR
    A[Angles, speeds, accelerations] --> B[Parent to child: motion]
    B --> C[Each link's own wrench]
    C --> D[Child to parent: accumulate forces]
    D --> E[Motor torques]
```

## Implement both walks

```python
--8<-- "docs/mathematics/code/robot.py:rnea"
```

Inspect `velocity`, `spatial_acceleration`, and `force` during the first walk. Then inspect how
`force` changes during the backward walk. The distinction between a body's own force and its
accumulated subtree force will matter when we differentiate this program.

## Check against numbers you can calculate by hand

At $q=(0,\pi/2)$ with zero speed and acceleration, gravity acts on link 1 half a metre from the base
and on link 2 one metre horizontally from the base. The base torque is
$9.81(1/2+1)=14.715$ N m. Link 2 is vertical, so its own hinge needs no holding torque.

```sh
python3 docs/mathematics/code/check_lessons.py rnea
```

```text
Holding torques: [14.715, 0]; torques for acceleration [1, 2]: [17.04833333, 1]
```

The second calculation includes inertia and coupling between the rods. The next lesson will explain
those numbers using the mass matrix.

## Try it

With zero speed and acceleration, change gravity to `[0, 0, 0]`. Then try the branching model from
lesson 5. Is the parent's torque assigned once for each child, or accumulated?

??? success "Check your answer"

    With zero gravity the holding torques are zero. Each child force is accumulated into the parent;
    overwriting the parent force drops one branch. A model with $n$ links still needs two walks,
    even when it branches.

To add a known body-local external wrench later, subtract it from `force[i]` during initialization:
it supplies part of the force the motors would otherwise have to produce. Its frame and reference
origin must match that link's wrench coordinates.

[Next: discover the mass matrix and use it to solve forward dynamics →](mass-matrix-products.md)
