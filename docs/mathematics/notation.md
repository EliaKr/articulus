# Notation and array shapes

Use this page as a reference while working through the course. Each lesson introduces the symbols
it needs before using them. The same symbol keeps the same role throughout the lessons.

## Points, joints, and bodies

| Symbol | Meaning | NumPy shape |
| --- | --- | --- |
| $x$, $x_{\mathrm{tip}}$ | A point's coordinates, such as the hand position | `(2,)` or `(3,)` |
| $r$ | Translation between frame origins | `(3,)` |
| $\pi(i)$ | Parent index of link $i$; $-1$ means the world | One integer |
| $q$, $v$, $a$ | Joint angles, joint speeds, joint accelerations | `(n,)` each |
| $\tau$ | Motor torques, one per joint | `(n,)` |
| $V=[\omega;\nu]$ | Body angular and linear velocity | `(6,)` |
| $A$ | Body spatial acceleration | `(6,)` |
| $F=[n;f]$ | Body wrench: torque about the frame origin and force | `(6,)` |
| $H=[\ell;\mu]=\mathcal I V$ | Spatial momentum: angular and linear momentum | `(6,)` |
| $\mathcal I$, $I_C$ | Spatial inertia; rotational inertia about the center of mass | `(6, 6)`; `(3, 3)` |
| $c$ | Center-of-mass position | `(3,)` |
| $S$ | Hinge motion direction, $[0,0,1,0,0,0]^{\mathsf T}$ | `(6,)` |
| $\gamma_i=V_i\times(Sv_i)$ | Speed-dependent spatial acceleration term | `(6,)` |
| $b_i$, $b_i^A$ | Body bias wrench; articulated bias wrench in ABA | `(6,)` |
| $h(q,v)$ | Joint torque bias in $Ma+h=\tau$ | `(n,)` |

The letter $n$ inside a wrench is a three-component torque. The $n$ in an array shape is the
number of joints. Code uses `force[:3]` for the former and `len(q)` for the latter.
The Greek letter $\nu$ (nu) denotes body linear velocity; $v$ denotes joint speeds.
The frame's origin is understood for every body velocity and torque.

## A transform and its action on motion

$T_{B\leftarrow A}$ maps point coordinates from frame A into frame B:

$$
T_{B\leftarrow A}=\begin{bmatrix}R&r\\0&1\end{bmatrix},
\qquad x_B=Rx_A+r.
$$

Its **adjoint** acts on six-component motions:

$$
\operatorname{Ad}_{T}=\begin{bmatrix}R&0\\{}[r]_\times R&R\end{bmatrix},
\qquad V_B=\operatorname{Ad}_{T_{B\leftarrow A}}V_A.
$$

The arrow names the destination on the left. In tree algorithms, abbreviate
$T_i=T_{i\leftarrow\pi(i)}$. Thus $\operatorname{Ad}_{T_i}$ carries parent motion to child,
and $\operatorname{Ad}_{T_i}^{\mathsf T}$ carries a child wrench back to its parent. The latter
follows from equality of power in the two frames; it is derived in [lesson 4](spatial.md).

In code, `Ad[i]` stores the six-by-six matrix $\operatorname{Ad}_{T_i}$.
`transforms` builds these matrices from the model's child-to-parent placements by inverting each pose.
The advanced PDF uses the equivalent frame notation $T_i={}^{i}T_{\pi(i)}$ and the same adjoint action.

## Changes and sensitivities

| Symbol | Meaning | Code |
| --- | --- | --- |
| $dq,dv,da,d\tau$ | Chosen directions in the joint inputs | `dq`, `dv`, `da`, `dtau` |
| $\delta y$ | Output change per unit perturbation parameter | JVP output |
| $\bar y$ | Weight on an output change, often a loss derivative | VJP seed |
| $\bar q,\bar v,\bar\tau$ | Input sensitivities returned by a VJP | `q_bar`, `speed_bar`, `torque_bar` |
| $\Delta t$ | Simulation time step | `dt` |
| $N$ | Number of simulation steps | `len(controls)` |

An actual small input change is $\varepsilon\,dq$. Its predicted output change is
$\varepsilon\,\delta y$. A bar instead tells us how to turn an output change into a scalar loss change:
$\delta L=\bar y^{\mathsf T}\delta y$. Lessons [9](jvp.md) and [10](vjp.md) develop this distinction.

[Return to the course →](index.md)
