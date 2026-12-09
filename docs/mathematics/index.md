# Robot dynamics from scratch

How does a simulator turn a motor torque into a moving robot? How can a learning algorithm work out
which torque would improve that motion? This course builds the answers, one small program at a time.

You need basic Python: variables, functions, loops, and lists. We introduce vectors, matrices,
derivatives, and robot terminology as we use them. You do not need previous robotics or calculus.
Work through the lessons in order; the later ones build on code you have already understood.

Our running robot has two one-metre links and two hinges. You will first find its hand position,
then calculate the torques needed to move it, simulate its motion, and differentiate a short simulation.
The same tree algorithms will also work on a robot with branches.

![The two-link arm used throughout the course](figures/learning-arm.svg)

## What you will build

| Lesson | The question | What you implement |
|---|---|---|
| [1. One link, one motor](first-robot.md) | What torque keeps a rod horizontal? | A single-joint dynamics equation |
| [2. Where is the hand?](kinematics.md) | How do two angles determine a position? | Rotations and forward kinematics |
| [3. Small changes](jacobians.md) | How does the hand respond to a small angle change? | Derivatives, a Jacobian, and force mapping |
| [4. Motion and force in 3D](spatial.md) | How can we reuse one set of equations for every link? | Six-component vectors, transforms, and inertia |
| [5. Store a robot](model.md) | What data does an algorithm actually need? | A tiny tree model |
| [6. Calculate motor torques](rnea.md) | What forces produce the requested accelerations? | RNEA, with two tree walks |
| [7. Find the mass matrix](mass-matrix-products.md) | How do the joints' accelerations affect each other? | A simple matrix construction, CRBA, and a dense solve |
| [8. Simulate without the matrix](aba.md) | Can we solve for accelerations directly? | ABA, by eliminating one joint at a time |
| [9. Carry a small change through the robot](jvp.md) | How does a perturbation change every output? | Analytical JVPs of RNEA and ABA |
| [10. Send a loss backward](vjp.md) | Which inputs should change to improve an output? | Analytical VJPs of RNEA and ABA |
| [11. Learn through a simulation](simulation-and-learning.md) | How do we improve a whole torque sequence? | A time step, rollout, and backward gradient |
| [12. Add another feature](extending.md) | How do we add energy, a center of mass, or a constraint? | Small extensions and routes to the advanced material |

Each lesson introduces a problem, builds the equations, shows executable code, and gives numbers you
can check. Exercises have expandable answers. Try changing the code before reading the answer.
The [notation and array shapes](notation.md) page is a reference for the symbols used throughout.

## Run the examples

Get a checkout of Articulus and use a Python environment with NumPy installed. The teaching code
uses **only NumPy**; you do not need to build or install Articulus.

```sh
python3 docs/mathematics/code/check_lessons.py first-robot
```

As you progress, use the command shown in each lesson. To check the whole implementation:

```sh
python3 docs/mathematics/code/check_lessons.py
```

The complete [implementation](code/robot.py) and [worked-example checks](code/check_lessons.py) are
small downloadable files. If you are building your own `robot.py` alongside the lessons, start with:

```python
import numpy as np
from dataclasses import dataclass
```

Then add the functions as you encounter them. Code blocks in the lessons include the actual implementation, so the
examples you read are the examples being checked.

## What this course implements

We start with a fixed base and one hinge per link. All hinges rotate about their link's local
z axis; fixed joint placements can turn those axes in space. The code handles any tree whose parents
are listed before their children. It deliberately uses ordinary arrays, explicit loops, and small
matrix operations that you can inspect.

Articulus also handles floating bases, more joint types, contacts, mimic joints, and several execution
backends. The [coverage map](coverage.md) connects this course to those features, and
[Algorithms and references](algorithms.md) lists every primal, dense-derivative, JVP, and VJP algorithm
with its literature references and how each relates to prior work.
The [mathematics PDF](../articulus_math.pdf) is the advanced reference for full derivations and scope;
the website lessons are written independently. For using the library's API, start with the
[API tutorials](../tutorials/index.md).

[Start lesson 1: one link, one motor →](first-robot.md)
