# 03. Floating-base contact simulation

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/03_contact_simulation.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/03_contact_simulation.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/03_contact_simulation.py){ .md-button }

## The big picture

Simulating a legged robot on the ground requires enforcing zero-acceleration (and Baumgarte-stabilized velocity /
position) constraints at the stance feet while advancing the floating base on $\mathrm{SE}(3)$. Articulus's
`constrained_step` couples constrained forward dynamics (`Direct` or `Recursive` solver) with semi-implicit Euler
integration in a single call, returning the next state $(\boldsymbol{q}_{t+1}, \boldsymbol{v}_{t+1})$ and the
constraint impulses / ground-reaction forces $\boldsymbol{\lambda}_t$.

This example simulates a floating-base Go2 (or A1) quadruped standing and crouching on four rigid point contacts
under a lateral base push, verifying foot-pinning accuracy, quiet-standing weight support
$\sum_i \lambda_{i,z} \approx m g$, and posture stability.

## Walkthrough

**Setting up the contact set.** Each foot frame is registered as a 3-DoF point contact in `LOCAL_WORLD_ALIGNED`
coordinates, paired with `ConstraintSettings` choosing either the `Direct` (Cholesky Delassus) or `Recursive`
(PV-OSIM) solver and Baumgarte gains $(K_p, K_d)$:

=== "C++"

    ```cpp
    std::vector<Contact> foot_contacts;
    for (const char* leg : { "FL", "FR", "RL", "RR" }) {
        foot_contacts.push_back(
            { model.frame_index(std::string(leg) + "_foot"),
              ContactKind::Point, ReferenceFrame::LocalWorldAligned });
    }
    const ContactSet<double> contacts(model, foot_contacts);
    ConstraintSettings<double> settings;
    settings.solver = ConstraintSolver::Direct;
    settings.Kp = 100.0;
    settings.Kd = 20.0;
    ```

=== "Python"

    ```python
    feet = [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR")]
    contacts = arti.ContactSet(
        model, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
    )
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=100.0, Kd=20.0)
    ```

=== "PyTorch"

    ```python
    contacts = arti.ContactSet(
        model, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
    )
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=100.0, Kd=20.0)
    ws = at.make_workspace(model, args.batch, device=device)
    ```

**Stepping with external pushes.** At every step, a joint PD law tracks a gentle crouching reference while an
external lateral wrench `(15, -10, 0) N` pushes the floating base mid-rollout:

=== "C++"

    ```cpp
    constrained_step<double>(model, ws, contacts, q.data(), v.data(), tau.data(), dt,
        settings, q_next.data(), v_next.data(), lam.data(), nullptr, nullptr, f_ext.data());
    ```

=== "Python"

    ```python
    q, v, lam, _ = arti.constrained_step(
        model, contacts, q, v, tau, args.dt, settings=settings, external_forces=f_ext
    )
    ```

=== "PyTorch"

    ```python
    q_cfg, v, lam = at.constrained_step(
        model, contacts, q_cfg, v, tau, args.dt,
        settings=settings, external_forces=f_ext, workspace=ws
    )
    ```

**Checks.** Verifies that all four feet drift by less than 5 mm, that the quiet-standing vertical ground-reaction
force matches total robot weight within 5%, and that the base stays upright after the lateral push.

## Options

- `--robot go2|a1` (C++ / Python, default `go2`)
- `--solver direct|recursive` (default `direct`)
- `--batch` (PyTorch, default `16`), `--device auto|cpu|cuda` (PyTorch)
- `--seconds`, `--dt`, `--viewer` (C++ / Python)

## Try it

=== "C++"

    ```sh
    ./articulus_example_03_contact_simulation --solver recursive --viewer
    ```

=== "Python"

    ```sh
    python examples/python/03_contact_simulation.py --solver recursive --viewer
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/03_contact_simulation.py --batch 64
    ```
