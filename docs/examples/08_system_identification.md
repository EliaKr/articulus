# 08. System identification

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/08_system_identification.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/08_system_identification.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/08_system_identification.py){ .md-button }

## The big picture

Real robots have unmodelled joint damping, dry friction, and unknown payloads at the end effector. Because
inverse dynamics $\mathrm{RNEA}(\boldsymbol{q}, \boldsymbol{v}, \boldsymbol{a})$ is linear in joint damping
$\boldsymbol{d}$, smooth Coulomb friction $\boldsymbol{f} \odot \tanh(\boldsymbol{v} / v_{\text{scale}})$, and
end-effector payload mass $m_{\text{pay}}$, we can recover all unknown parameters from noisy
$(\boldsymbol{q}_s, \boldsymbol{v}_s, \boldsymbol{a}_s, \boldsymbol{\tau}_s)$ trajectory observations by solving
the Gauss–Newton normal equations on the inverse-dynamics residual:

$$
\boldsymbol{r}_s(\boldsymbol{\theta})
= \mathrm{RNEA}_{\text{nom}}(\boldsymbol{q}_s, \boldsymbol{v}_s, \boldsymbol{a}_s)
+ \boldsymbol{d} \odot \boldsymbol{v}_s
+ \boldsymbol{f} \odot \tanh\!\left(\frac{\boldsymbol{v}_s}{v_{\text{scale}}}\right)
+ \boldsymbol{J}_{\text{ee}, z}(\boldsymbol{q}_s)^{\mathsf T} (m_{\text{pay}} g)
- \boldsymbol{\tau}_s.
$$

## Walkthrough

**Generating noisy plant observations.** Construct the ground-truth plant via `model.with_damping(...)` and
`model.with_friction(...)`, evaluate `rnea` + the payload gravity wrench along a multi-frequency sinusoidal
excitation trajectory, and add Gaussian torque sensor noise.

**Building the regressor & solving normal equations.** Using `rnea` on the nominal model and `frame_jacobian`
(`LOCAL_WORLD_ALIGNED`, z-row) at each sample:

=== "C++"

    ```cpp
    rnea(nominal, ws_nom, qs[s].data(), vs[s].data(), as[s].data(), tau_nom.data());
    frame_jacobian(nominal, ws_nom, qs[s].data(), ee_frame, J_ee.data(),
        ReferenceFrame::LocalWorldAligned);
    const double phi_d = vs[s][j];
    const double phi_f = std::tanh(vs[s][j] / v_scale);
    const double phi_m = J_ee[j * 6 + 5] * g_mag;
    ```

=== "Python"

    ```python
    tau_nom = arti.rnea(nominal, qs[s], vs[s], accs[s])
    J_ee = arti.frame_jacobian(nominal, qs[s], ee, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    Phi[np.arange(n_act), np.arange(n_act)] = vs[s, :n_act]
    Phi[np.arange(n_act), n_act + np.arange(n_act)] = np.tanh(vs[s, :n_act] / v_scale)
    Phi[:, 2 * n_act] = J_ee[5, :n_act] * g_mag
    ```

=== "PyTorch"

    ```python
    tau_nom = at.rnea(nominal, qs, vs, accs, workspace=ws_nom)
    J_ee = at.frame_jacobian(nominal, qs, ee,
        reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, workspace=ws_nom)
    JTJ = torch.einsum("sji,sjl->il", Phi, Phi) + 1e-9 * eye
    JTr = torch.einsum("sji,sj->i", Phi, r0)
    theta = torch.linalg.solve(JTJ, -JTr)
    ```

**Checks.** Verifies that recovered joint damping, joint friction, and payload mass all match ground truth within
a few percent despite torque sensor noise (and recovers payload mass to `< 0.1%`).

## Options

- `--samples` (default `200`), `--noise` (default `0.02` Nm), `--seed` (default `0`), `--device auto|cpu|cuda` (PyTorch).

## Try it

=== "C++"

    ```sh
    ./articulus_example_08_system_identification --samples 200 --noise 0.02
    ```

=== "Python"

    ```sh
    python examples/python/08_system_identification.py --samples 200 --noise 0.02
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/08_system_identification.py --samples 200 --noise 0.02
    ```
