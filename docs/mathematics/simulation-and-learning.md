# 11. Learn through a simulation

**Build:** a short simulation, its backward gradient, and a simple controller with learnable gains.

We can calculate acceleration from torque and differentiate that calculation. A simulation adds
one more ingredient: use acceleration to update speed, then use speed to update position. Repeating
this small step makes a trajectory. Reversing its steps gives a learning algorithm.

## Advance the robot by one small time interval

Choose a fixed time step $\Delta t$, such as 0.01 seconds. Compute

$$
\boldsymbol{a}=\operatorname{ABA}(\boldsymbol{q},\boldsymbol{v},\boldsymbol{\tau}),\qquad
\boldsymbol{v}_{\mathrm{next}}=\boldsymbol{v}+\Delta t\,\boldsymbol{a},\qquad
\boldsymbol{q}_{\mathrm{next}}=\boldsymbol{q}+\Delta t\,\boldsymbol{v}_{\mathrm{next}}.
$$

This is **semi-implicit Euler**: update speed first, then use that new speed to move. Our joint
angles are ordinary scalar hinge coordinates, so addition is appropriate. A floating-base pose
would require a different integration operation; that extension belongs to the advanced reference.

```python
--8<-- "docs/mathematics/code/robot.py:step_forward"
```

We can reverse this function using just the multiplication and addition rules from lesson 10.

## Reverse the three assignments

Suppose later calculations supply `next_q_bar` and `next_speed_bar`.

1. `next_q = q + dt * next_speed` sends `next_q_bar` directly to `q`, and
   `dt * next_q_bar` to `next_speed`.
2. `next_speed` also has its own output cotangent. Add the two paths:
   $\boldsymbol{b}=\bar{\boldsymbol{v}}_{\mathrm{next}}+\Delta t\,\bar{\boldsymbol{q}}_{\mathrm{next}}$.
3. `next_speed = speed + dt * acceleration` sends $\boldsymbol{b}$ directly to `speed` and $\Delta t\,\boldsymbol{b}$ to acceleration.
4. Seed `aba_vjp` with $\Delta t\,\boldsymbol{b}$. Add its returned angle and speed cotangents to the direct contributions.

The additions are essential. Keeping only the route through acceleration would discard the fact
that the next position contains the current position, and the next speed contains the current speed.

```python
--8<-- "docs/mathematics/code/robot.py:step_reverse"
```

## Carry a forward direction through the same step

The forward rule is equally direct: first calculate the acceleration direction, then differentiate
both updates. The time step stays fixed.

```python
--8<-- "docs/mathematics/code/robot.py:step_direction"
```

Pair the two returned directions with any two output cotangents and compare with the step VJP's
input pairing. This checks that the forward and backward versions describe the same update.

## Give a complete motion a loss

For a sequence of $N$ control torques, store each step's inputs, then advance the robot. At the end,
penalize motion away from the initial pose, residual speed, and large controls:

$$
L=\frac{1}{2}\|\boldsymbol{q}_N-\boldsymbol{q}_0\|^2+0.05\|\boldsymbol{v}_N\|^2+0.0005\sum_{t=0}^{N-1}\|\boldsymbol{\tau}_t\|^2.
$$

The squared norm $\|\boldsymbol{x}\|^2$ means “square each entry and add them.” Here $\boldsymbol{q}_0$ is a fixed target as
well as the fixed starting angle. We are differentiating the controls, not the starting state.

The final angle seed is $\boldsymbol{q}_N-\boldsymbol{q}_0$, the final speed seed is $0.1\boldsymbol{v}_N$, and the direct control-penalty
gradient is $0.001\boldsymbol{\tau}_t$. These follow by differentiating each squared term.

## Walk backward through time

At the last step, call `step_vjp` with the final seeds. Its returned torque cotangent is the loss
change per torque change at that step. Its angle and speed cotangents become the output seeds for
the preceding step. Continue until the first step.

```python
--8<-- "docs/mathematics/code/robot.py:rollout"
```

The `.copy()` calls keep the state at each time rather than a reference to an array that may later
change. The backward pass needs the original input values to evaluate each local derivative.

This backward traversal is **backpropagation through time**, often abbreviated **BPTT**. There is
no new differentiation rule: we repeatedly apply the step's pullback.

## Improve the controls

```sh
python3 docs/mathematics/code/check_lessons.py simulation
```

```text
Rollout loss: 0.41007408; after one gradient step: 0.39712747
Feedback policy: gain pullback agrees with a directional finite difference
```

The first example starts at $\boldsymbol{q}=(0,\pi/2)$, with zero speed, and uses 20 zero-torque steps. It then
tries `new_controls = controls - 10 * gradient`. Recomputing the loss confirms improvement.
The learning rate 10 is a choice for this example, not part of the derivative algorithm.

Check the entire gradient with one perturbation of the entire torque sequence:

$$
\sum_t\bar{\boldsymbol{\tau}}_t^{\mathsf T}d\boldsymbol{\tau}_t\approx
\frac{L(\boldsymbol{\tau}+\varepsilon d\boldsymbol{\tau})-L(\boldsymbol{\tau}-\varepsilon d\boldsymbol{\tau})}{2\varepsilon}.
$$

This checks the chain of many time steps, rather than only the local ABA derivative.

## Take it further: learn two controller gains

Instead of choosing each torque independently, let a controller compute it from the current state:

$$
\boldsymbol{\tau}_t=k_p(\boldsymbol{q}_*-\boldsymbol{q}_t)-k_d \boldsymbol{v}_t.
$$

The first term pulls angles toward the target $\boldsymbol{q}_*$. The second opposes speed. The two numbers
$k_p$ and $k_d$ are the controller's parameters; learning means changing them to reduce the final loss.

After each step VJP returns $\bar{\boldsymbol{\tau}}_t$, reverse the controller too:

$$
\bar{k}_p\mathrel{+}=\bar{\boldsymbol{\tau}}_t^{\mathsf T}(\boldsymbol{q}_*-\boldsymbol{q}_t),\qquad
\bar{k}_d\mathrel{+}=-\bar{\boldsymbol{\tau}}_t^{\mathsf T}\boldsymbol{v}_t,
$$

$$
\bar{\boldsymbol{q}}_t\mathrel{+}=-k_p\bar{\boldsymbol{\tau}}_t,\qquad
\bar{\boldsymbol{v}}_t\mathrel{+}=-k_d\bar{\boldsymbol{\tau}}_t.
$$

The last two terms account for **feedback**: changing a state also changes the torque the controller
will choose. Add them before continuing to the previous step.

```python
--8<-- "docs/mathematics/code/robot.py:policy"
```

Here the loss is only the final angle error and speed penalty. It has no control penalty. The
finite-difference check perturbs the gains and reruns the controller at every step. A neural network
policy would receive the same torque cotangent and return its own state and parameter cotangents.

## Try it

Compare a gain-gradient check that recomputes the feedback controller with one that reuses the
original recorded torque sequence after changing the gains.

??? success "Check your answer"

    The first evaluates the function we are differentiating. The second does not depend on the
    changed gains at all: it simulates fixed controls. It cannot check the feedback-policy gradient.

Try changing the number of steps or the time step. A useful local derivative does not guarantee that
a very large integration step or learning rate will produce a good trajectory. Recheck the actual loss.

!!! tip "In Articulus"
    Batched semi-implicit Euler steps and their analytical derivatives are built in (`step_jvp` / `step_vjp` on SIMD and CUDA batches, and `articulus.torch` for end-to-end PyTorch training with CUDA graphs and `torch.compile`). See the [Simulation guide](../guides/simulation.md), [PyTorch guide](../guides/pytorch.md), and [C++ SIMD/CUDA APIs](../reference/cpp/simd/dynamics.md).

[Next: add a center of mass, energy, and one constraint →](extending.md)
