# 05. Direct shooting trajectory optimization

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/05_trajectory_optimization.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/05_trajectory_optimization.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/05_trajectory_optimization.py){ .md-button }

## The big picture

Direct shooting optimizes an open-loop torque trajectory $\boldsymbol{U} = (\boldsymbol{\tau}_0, \dots, \boldsymbol{\tau}_{T-1})$
to drive a Panda arm from an initial pose to a target end-effector position $\boldsymbol{p}^*$ with low terminal
velocity and smooth torques:

$$
\min_{\boldsymbol{U}} \;
\frac{w_p}{2} \|\boldsymbol{p}_{\text{ee}}(\boldsymbol{q}_T) - \boldsymbol{p}^*\|_2^2
+ \frac{w_v}{2} \|\boldsymbol{v}_T\|_2^2
+ \frac{w_u}{2} \sum_{t=0}^{T-1} \|\boldsymbol{\tau}_t\|_2^2.
$$

In C++ and pure Python, this example uses `step_derivatives` to compute exact per-step dense Jacobians
$(\partial \boldsymbol{q}_{t+1}/\partial \boldsymbol{q}_t, \dots, \partial \boldsymbol{v}_{t+1}/\partial \boldsymbol{\tau}_t)$
and propagates reverse-mode adjoints along the trajectory. In PyTorch, the same optimization runs through
matrix-free `at.step` + `loss.backward()` across a batch of trajectories on CPU or CUDA.

## Walkthrough

**Forward pass & derivatives.** Warm-start $\boldsymbol{U}$ with initial gravity compensation
$\boldsymbol{g}(\boldsymbol{q}_0) = \mathrm{RNEA}(\boldsymbol{q}_0, \mathbf{0}, \mathbf{0})$, then roll out $T$
steps:

=== "C++"

    ```cpp
    step_derivatives(model, ws, dws, q.data(), v.data(), tau, dt,
        q_next.data(), v_next.data(),
        J.dq_dq.data(), J.dq_dv.data(), J.dq_dtau.data(),
        J.dv_dq.data(), J.dv_dv.data(), J.dv_dtau.data());
    ```

=== "Python"

    ```python
    dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, q, v = arti.step_derivatives(
        model, q, v, U[t], dt
    )
    ```

=== "PyTorch"

    ```python
    q, v = q0, v0
    for t in range(args.steps):
        q, v = at.step(model, q, v, U[t], args.dt, workspace=ws)
    _, p_ee = at.frame_placement(model, q, ee, workspace=ws)
    ```

**Backward adjoints & optimization.** The terminal end-effector cotangent is pulled back through `frame_jacobian`
(in C++ / Python) or automatically via `cost.backward()` (in PyTorch), verified against central finite differences,
and minimized with Adam.

**Checks.** Verifies the analytic trajectory gradient against finite differences (`rel err < 1e-4`), confirms
terminal end-effector error is `< 1 cm`, and checks that total trajectory cost drops by more than 75%.

## Options

- `--steps` (default `25`), `--iters` (default `100`), `--dt` (default `0.02`)
- `--viewer` (C++ / Python)
- `--batch`, `--device auto|cpu|cuda` (PyTorch)

## Try it

=== "C++"

    ```sh
    ./articulus_example_05_trajectory_optimization --viewer
    ```

=== "Python"

    ```sh
    python examples/python/05_trajectory_optimization.py --viewer
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/05_trajectory_optimization.py --batch 16
    ```
