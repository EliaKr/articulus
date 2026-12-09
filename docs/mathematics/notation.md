# Notation and array shapes

Use this page as a reference while working through the course. Each lesson introduces the symbols
it needs before using them. The same symbol keeps the same role throughout the lessons.

Ordinary vectors are **bold lowercase**, such as $\boldsymbol{x}$ and $\boldsymbol{\tau}$;
matrices are **bold uppercase**, such as $\boldsymbol{R}$ and $\boldsymbol{M}$.
Use `\boldsymbol{...}` for both Latin and Greek symbols. Spatial quantities use
**bold calligraphic** symbols, such as $\boldsymbol{\mathcal{V}}$ and
$\boldsymbol{\mathcal{I}}$, written `\boldsymbol{\mathcal{V}}` and `\boldsymbol{\mathcal{I}}`.
Their angular and linear components are ordinary bold lowercase vectors.
Scalars, counts, frame labels, and individual coordinates such as $q_i$ stay unbolded.
Matrix–vector, matrix–matrix, and scalar products are written by juxtaposition; vector inner products and dual pairings are written explicitly via transpose ($\boldsymbol{u}^{\mathsf T}\boldsymbol{v}$). When a cross product appears as a standalone matrix operator, we write $[\boldsymbol{x}]_\times$ (3×3), $[\boldsymbol{\mathcal{V}}]_\times$ (6×6 motion cross-product matrix), and $[\boldsymbol{\mathcal{V}}]_{\times^*}=-[\boldsymbol{\mathcal{V}}]_\times^{\mathsf T}$ (6×6 force cross-product matrix).
The single-joint quantities in lesson 1 are scalars; $\boldsymbol{q}$ later collects all joint angles.

## Points, joints, and bodies

| Symbol | Meaning | NumPy shape |
| --- | --- | --- |
| $\boldsymbol{x}$, $\boldsymbol{x}_{\mathrm{tip}}$ | A point's coordinates, such as the hand position | `(2,)` or `(3,)` |
| $\boldsymbol{r}$ | Translation between frame origins | `(3,)` |
| $\pi(i)$ | Parent index of link $i$; $-1$ means the world | One integer |
| $\boldsymbol{q}$, $\boldsymbol{v}$, $\boldsymbol{a}$ | Joint angles, joint speeds, joint accelerations | `(n,)` each |
| $\boldsymbol{\tau}$ | Motor torques, one per joint | `(n,)` |
| $\boldsymbol{\mathcal{V}}=[\boldsymbol{\omega};\boldsymbol{\nu}]$ | Body angular and linear velocity | `(6,)` |
| $\boldsymbol{\mathcal{A}}$ | Body spatial acceleration | `(6,)` |
| $\boldsymbol{\mathcal{F}}=[\boldsymbol{n};\boldsymbol{f}]$ | Body wrench: torque about the frame origin and force | `(6,)` |
| $\boldsymbol{\mathcal{H}}=[\boldsymbol{\ell};\boldsymbol{p}]=\boldsymbol{\mathcal{I}} \boldsymbol{\mathcal{V}}$ | Spatial momentum: angular and linear momentum | `(6,)` |
| $\boldsymbol{\mathcal{I}}$, $\boldsymbol{I}_C$ | Spatial inertia; rotational inertia about the center of mass | `(6, 6)`; `(3, 3)` |
| $\boldsymbol{c}$ | Center-of-mass position | `(3,)` |
| $\boldsymbol{\mathcal{S}}$ | Hinge motion direction, $[0,0,1,0,0,0]^{\mathsf T}$ | `(6,)` |
| $\boldsymbol{\mathcal{C}}_i=\boldsymbol{\mathcal{V}}_i\times(\boldsymbol{\mathcal{S}}v_i)$ | Speed-dependent spatial acceleration term | `(6,)` |
| $\boldsymbol{\mathcal{B}}_i$, $\boldsymbol{\mathcal{B}}_i^A$ | Body bias wrench; articulated bias wrench in ABA | `(6,)` |
| $\boldsymbol{h}(\boldsymbol{q},\boldsymbol{v})$ | Joint torque bias in $\boldsymbol{M}\boldsymbol{a}+\boldsymbol{h}=\boldsymbol{\tau}$ | `(n,)` |

The letter $\boldsymbol{n}$ inside a wrench is a three-component torque. The $n$ in an array shape is the
number of joints. Code uses `force[:3]` for the former and `len(q)` for the latter.
The Greek letter $\boldsymbol{\nu}$ (nu) denotes body linear velocity; $\boldsymbol{v}$ denotes joint speeds.
The frame's origin is understood for every body velocity and torque.
Linear momentum is $\boldsymbol{p}$ and angular momentum is $\boldsymbol{\ell}$.
In inertia formulas, $\boldsymbol{h}=m\boldsymbol{c}$ denotes a first mass moment, distinct from the joint bias
$\boldsymbol{h}(\boldsymbol{q},\boldsymbol{v})$. A scalar $\mu$ may denote
solver regularization. The scalar energies $T$ and $V$ differ from the pose
$\boldsymbol{T}$ and spatial velocity $\boldsymbol{\mathcal{V}}$.

## A transform and its action on motion

$\boldsymbol{T}_{B\leftarrow A}$ maps point coordinates from frame A into frame B:

$$
\boldsymbol{T}_{B\leftarrow A}=\begin{bmatrix}\boldsymbol{R}&\boldsymbol{r}\\0&1\end{bmatrix},
\qquad \boldsymbol{x}_B=\boldsymbol{R}\boldsymbol{x}_A+\boldsymbol{r}.
$$

Its **adjoint** acts on six-component motions:

$$
\operatorname{Ad}_{\boldsymbol{T}}=\begin{bmatrix}\boldsymbol{R}&0\\{}[\boldsymbol{r}]_\times \boldsymbol{R}&\boldsymbol{R}\end{bmatrix},
\qquad \boldsymbol{\mathcal{V}}_B=\operatorname{Ad}_{\boldsymbol{T}_{B\leftarrow A}}\boldsymbol{\mathcal{V}}_A.
$$

The arrow names the destination on the left. In tree algorithms, abbreviate
$\boldsymbol{T}_i=\boldsymbol{T}_{i\leftarrow\pi(i)}$. Thus $\operatorname{Ad}_{\boldsymbol{T}_i}$ carries parent motion to child,
and $\operatorname{Ad}_{\boldsymbol{T}_i}^{\mathsf T}$ carries a child wrench back to its parent. The latter
follows from equality of power in the two frames; it is derived in [lesson 4](spatial.md).

In code, `Ad[i]` stores the six-by-six matrix $\operatorname{Ad}_{\boldsymbol{T}_i}$.
`transforms` builds these matrices from the model's child-to-parent placements by inverting each pose.
The advanced PDF uses the equivalent frame notation $\boldsymbol{T}_i={}^{i}\boldsymbol{T}_{\pi(i)}$ and the same adjoint action.

## Changes and sensitivities

| Symbol | Meaning | Code |
| --- | --- | --- |
| $d\boldsymbol{q},d\boldsymbol{v},d\boldsymbol{a},d\boldsymbol{\tau}$ | Chosen directions in the joint inputs | `dq`, `dv`, `da`, `dtau` |
| $\delta \boldsymbol{y}$ | Output change per unit perturbation parameter | JVP output |
| $\bar{\boldsymbol{y}}$ | Weight on an output change, often a loss derivative | VJP seed |
| $\bar{\boldsymbol{q}},\bar{\boldsymbol{v}},\bar{\boldsymbol{\tau}}$ | Input sensitivities returned by a VJP | `q_bar`, `speed_bar`, `torque_bar` |
| $\Delta t$ | Simulation time step | `dt` |
| $N$ | Number of simulation steps | `len(controls)` |

An actual small input change is $\varepsilon\,d\boldsymbol{q}$. Its predicted output change is
$\varepsilon\,\delta \boldsymbol{y}$. A bar instead tells us how to turn an output change into a scalar loss change:
$\delta L=\bar{\boldsymbol{y}}^{\mathsf T}\delta \boldsymbol{y}$. Lessons [9](jvp.md) and [10](vjp.md) develop this distinction.

[Return to the course →](course.md)
