# 1. One link, one motor

**Build:** a function that tells us how much torque one motor must supply.

Imagine holding a one-metre rod at one end. Its mass is one kilogram, spread evenly along its length.
A hinge lets it rotate in a vertical plane. A motor at the hinge tries to hold or move it.

We measure its angle $q$ from the horizontal, with positive angles turning counterclockwise.
Thus $q=0$ means the rod points right; $q=\pi/2$ means it points up. Angles in the code are
in **radians**: half a turn is $\pi$ radians and a quarter turn is $\pi/2$.

![Gravity acts at the rod center; the horizontal lever arm sets the torque that the motor must balance](figures/rod-torque.svg)

## Begin with a rod that is not moving

Gravity pulls downward at the rod's center, half a metre from the hinge. A force's turning effect is
called **torque**. A perpendicular force of one newton, applied one metre from a hinge, produces
one newton-metre of torque.

The rod's weight is $mg=1\times9.81=9.81$ newtons. When it is horizontal, the motor needs

$$
\tau_{\mathrm{hold}}=mg\frac{l}{2}=4.905\ \mathrm{N\,m}
$$

to stop it falling. Here $m$ is mass and $l$ is length. At an angle $q$, the horizontal distance from
the hinge to the center is $(l/2)\cos q$, so

$$
\tau_{\mathrm{hold}}=mg\frac{l}{2}\cos q.
$$

The cosine explains something you can check physically: an exactly vertical rod has no gravity torque
about the hinge. A rod pointing left needs torque with the opposite sign.

## Now ask it to accelerate

Write $v$ for angular speed and $a$ for angular acceleration. Speed tells us how quickly the angle
changes; acceleration tells us how quickly that speed changes.

For translation, a mass resists acceleration through $F=ma$. For rotation, the corresponding quantity
is **moment of inertia**, $I$, and the equation is torque $=Ia$. Mass farther from a hinge is harder
to accelerate. For our uniform rod about its end,

$$
I=\frac{ml^2}{3}.
$$

For now this is the one physical result we take as given. [Lesson 4](spatial.md) explains how inertia
changes when we describe it at a different point. Adding the acceleration torque and the holding
torque gives the entire one-joint algorithm:

$$
\boxed{\tau=\frac{ml^2}{3}a+mg\frac{l}{2}\cos q.}
$$

The unknown on the left is what the motor must supply. Gravity is already included on the right.
For this single rigid rod, speed itself does not change the required hinge torque; we have not added
motor friction or air resistance.

## Implement it

```python
--8<-- "docs/mathematics/code/robot.py:pendulum"
```

Read `length**2` as “length squared.” NumPy's `cos` takes radians. Run the worked example:

```sh
python3 docs/mathematics/code/check_lessons.py first-robot
```

```text
Holding torque: 4.905 N m; release acceleration: -14.715 rad/s^2
```

The second number comes from asking the reverse question: if the motor applies zero torque,
what acceleration follows? Rearrange the same equation:

$$
a=\frac{\tau-mg(l/2)\cos q}{ml^2/3}.
$$

At $q=0$ and $\tau=0$, $a=-14.715$. The negative sign means the rod initially accelerates clockwise.
We have just implemented **inverse dynamics** (motion to torque) and derived **forward dynamics**
(torque to motion) for one joint.

## Try it

Double the mass. Does the holding torque change? Does the release acceleration change?

??? success "Check your answer"

    Holding torque doubles to $9.81$ N m. Release acceleration stays $-14.715$ rad/s² because mass
    multiplies both the inertia and the gravity torque and cancels in their ratio.

Double the length instead.

??? success "Check your answer"

    Holding torque doubles. Inertia grows by four, so release acceleration halves to $-7.3575$ rad/s².
    This is why replacing a long link with a point mass at its center gives the wrong dynamics.

[Next: find the hand position of a two-link arm →](kinematics.md)
