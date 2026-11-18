# Armature, damping and friction

These are off by default. A model can apply them to its joints, per velocity coordinate:

```cpp
const articulus::Model<double> geared = model.with_armature(armature)   // nv values
    .with_damping(damping)                                              // nv values
    .with_friction(friction, 0.1);                                      // nv values, velocity scale
```

Inverse dynamics is then

```text
tau = M(q) a + C(q, v) + g(q) + armature a + damping v + friction v / sqrt(v^2 + scale^2)
```

and every dynamics algorithm, derivative, JVP and VJP follows from it, on all backends: the mass matrix gains the
armature on its diagonal, and forward dynamics treats the damping and friction terms as torques that oppose the motion.
Friction is a smooth version of Coulomb friction, because a true sign function has no useful gradient. A smaller scale
is closer to Coulomb friction but stiffer: the largest slope is `friction / scale`, which can make gradients large and
explicit integration unstable. `with_friction` also takes one scale per coordinate.

Values on a model are shared by all robots of a batch, with no per-robot memory. A batch can give each robot its own,
in the layout of `q` and `v`:

```cpp
// values[robot * nv + coordinate]
batch.upload_armature(armature);
batch.upload_damping(damping);
batch.upload_friction(friction, velocity_scale);

// A reset of some robots: values[coordinate * robots.size() + i] for robots[i]
batch.upload_damping(robots, some_damping);

batch.clear_parameter_overrides(); // back to the model's values; frees the memory
```

A URDF `<dynamics>` tag fills in `joint_info()`, which is only descriptive until `model.with_joint_info_dynamics(scale)`
applies it. On a model with mimic joints, the values belong to the independent coordinates in `q` and `v`.
